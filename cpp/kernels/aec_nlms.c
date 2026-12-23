/* Time-domain NLMS AEC kernel; see aec_nlms.h. Own code, no third-party source. */
#include "aec_nlms.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#define NLMS_QUEUE 16

struct aec_nlms {
  nlms_cfg cfg;
  int M, R, L, B, H;          /* H = L - 1 + B history length per ref */
  float* w;                   /* [M][R][L], stored time-reversed: w[j] multiplies hist[t + j] */
  float* hist;                /* [R][H] chronological; sample t of the current block sits at L - 1 + t */
  float* q;                   /* [NLMS_QUEUE][R][B] */
  int q_head, q_len;
  float px;                   /* slow reference power per sample */
  float a_px;
  int hold_blocks;            /* Geigel hangover in blocks */
  int* hold;                  /* [M] */
  float* se;                  /* [M] smoothed residual energy per block */
  float* sd;                  /* [M] smoothed mic energy per block */
  float a_div;
  long resets, held, total;
};

static size_t al(size_t n) { return (n + 15) & ~(size_t)15; }

void nlms_default_cfg(nlms_cfg* c, int fs, int block, int num_mics, int num_refs) {
  c->fs = fs; c->block = block; c->num_mics = num_mics; c->num_refs = num_refs;
  c->filter_ms = 128.f; c->mu = 0.5f; c->delta = 0.1f; c->geigel_t = 0.f; c->hangover_ms = 60.f;
}

static int taps_of(const nlms_cfg* c) { return (int)lroundf(c->filter_ms * (float)c->fs / 1000.f); }

static int cfg_ok(const nlms_cfg* c) {
  return c && c->fs > 0 && c->block > 0 && c->num_mics >= 1 && c->num_refs >= 1 && c->filter_ms > 0 &&
         taps_of(c) >= 1 && c->mu > 0 && c->mu < 2 && c->delta >= 0 && c->hangover_ms >= 0;
}

size_t nlms_mem_size(const nlms_cfg* c) {
  if (!cfg_ok(c)) return 0;
  const size_t M = (size_t)c->num_mics, R = (size_t)c->num_refs, L = (size_t)taps_of(c), B = (size_t)c->block;
  return al(sizeof(aec_nlms)) + al(M * R * L * sizeof(float)) + al(R * (L - 1 + B) * sizeof(float)) +
         al((size_t)NLMS_QUEUE * R * B * sizeof(float)) + al(M * sizeof(int)) + 2 * al(M * sizeof(float));
}

aec_nlms* nlms_init(void* mem, size_t size, const nlms_cfg* c) {
  const size_t need = nlms_mem_size(c);
  if (!need || !mem || size < need) return NULL;
  uint8_t* p = (uint8_t*)mem;
  aec_nlms* s = (aec_nlms*)p; p += al(sizeof(aec_nlms));
  memset(s, 0, sizeof *s);
  s->cfg = *c;
  s->M = c->num_mics; s->R = c->num_refs; s->L = taps_of(c); s->B = c->block; s->H = s->L - 1 + s->B;
  s->w = (float*)p; p += al((size_t)s->M * s->R * s->L * sizeof(float));
  s->hist = (float*)p; p += al((size_t)s->R * s->H * sizeof(float));
  s->q = (float*)p; p += al((size_t)NLMS_QUEUE * s->R * s->B * sizeof(float));
  s->hold = (int*)p; p += al((size_t)s->M * sizeof(int));
  s->se = (float*)p; p += al((size_t)s->M * sizeof(float));
  s->sd = (float*)p;
  s->a_div = expf(-(float)s->B / (0.25f * (float)c->fs));
  s->a_px = expf(-(float)s->B / (1.0f * (float)c->fs));
  s->hold_blocks = (int)ceilf(c->hangover_ms * (float)c->fs / (1000.f * (float)s->B));
  nlms_reset(s);
  return s;
}

void nlms_reset(aec_nlms* s) {
  memset(s->w, 0, (size_t)s->M * s->R * s->L * sizeof(float));
  memset(s->hist, 0, (size_t)s->R * s->H * sizeof(float));
  memset(s->hold, 0, (size_t)s->M * sizeof(int));
  memset(s->se, 0, (size_t)s->M * sizeof(float));
  memset(s->sd, 0, (size_t)s->M * sizeof(float));
  s->q_head = s->q_len = 0;
  s->px = 0.f;
  s->resets = s->held = s->total = 0;
}

void nlms_push_render(aec_nlms* s, const float* const* ref) {
  if (s->q_len == NLMS_QUEUE) { s->q_head = (s->q_head + 1) % NLMS_QUEUE; s->q_len--; }   /* drop the oldest */
  float* dst = s->q + (size_t)((s->q_head + s->q_len) % NLMS_QUEUE) * s->R * s->B;
  for (int r = 0; r < s->R; ++r) memcpy(dst + (size_t)r * s->B, ref[r], (size_t)s->B * sizeof(float));
  s->q_len++;
}

int nlms_process_capture(aec_nlms* s, float* const* mic, int double_talk) {
  const int M = s->M, R = s->R, L = s->L, B = s->B, H = s->H;
  int underrun = 0;
  /* shift the history by one block and append the next render block (zeros on underrun) */
  for (int r = 0; r < R; ++r) {
    float* h = s->hist + (size_t)r * H;
    memmove(h, h + B, (size_t)(L - 1) * sizeof(float));
    if (s->q_len) memcpy(h + L - 1, s->q + ((size_t)s->q_head * R + r) * B, (size_t)B * sizeof(float));
    else memset(h + L - 1, 0, (size_t)B * sizeof(float));
  }
  if (s->q_len) { s->q_head = (s->q_head + 1) % NLMS_QUEUE; s->q_len--; }
  else underrun = 1;

  /* reference power: slow average (regulariser) and window max (Geigel) */
  double eb = 0.0;
  float xmax = 0.f;
  for (int r = 0; r < R; ++r) {
    const float* h = s->hist + (size_t)r * H;
    for (int i = L - 1; i < H; ++i) eb += (double)h[i] * h[i];
    if (s->cfg.geigel_t > 0.f)
      for (int i = 0; i < H; ++i) { const float a = fabsf(h[i]); if (a > xmax) xmax = a; }
  }
  s->px = s->px > 0.f ? s->a_px * s->px + (1.f - s->a_px) * (float)(eb / B) : (float)(eb / B);
  const float reg = s->cfg.delta * (float)L * s->px + 1e-9f;

  /* exact window energy at t = 0, then a running update */
  double e0 = 0.0;
  for (int r = 0; r < R; ++r) {
    const float* h = s->hist + (size_t)r * H;
    for (int j = 0; j < L; ++j) e0 += (double)h[j] * h[j];
  }

  for (int m = 0; m < M; ++m) {
    float* d = mic[m];
    int adapt = !underrun && double_talk != 1;
    if (adapt && s->cfg.geigel_t > 0.f) {
      float dmax = 0.f;
      for (int t = 0; t < B; ++t) { const float a = fabsf(d[t]); if (a > dmax) dmax = a; }
      if (dmax > s->cfg.geigel_t * xmax) s->hold[m] = s->hold_blocks + 1;
    }
    if (s->hold[m] > 0) { s->hold[m]--; adapt = 0; }
    s->total++;
    if (!adapt) s->held++;
    float* wm = s->w + (size_t)m * R * L;
    double ex = e0, ed = 0.0, ee = 0.0;
    for (int t = 0; t < B; ++t) {
      float y = 0.f;
      for (int r = 0; r < R; ++r) {
        const float* x = s->hist + (size_t)r * H + t;
        const float* w = wm + (size_t)r * L;
        for (int j = 0; j < L; ++j) y += w[j] * x[j];
      }
      const float dn = d[t], e = dn - y;
      ed += (double)dn * dn; ee += (double)e * e;
      d[t] = e;
      if (adapt) {
        const float g = s->cfg.mu * e / ((float)(ex > 0.0 ? ex : 0.0) + reg);
        for (int r = 0; r < R; ++r) {
          const float* x = s->hist + (size_t)r * H + t;
          float* w = wm + (size_t)r * L;
          for (int j = 0; j < L; ++j) w[j] += g * x[j];
        }
      }
      if (t + 1 < B)
        for (int r = 0; r < R; ++r) {   /* slide the window [t, t+L) -> [t+1, t+L+1) */
          const float* x = s->hist + (size_t)r * H + t;
          ex += (double)x[L] * x[L] - (double)x[0] * x[0];
        }
    }
    /* divergence guard on ~0.25 s smoothed energies (a single-block ratio fires falsely at far-end offsets,
       where the echo stops within the path tail but the misadjustment, driven by the last L samples, does not) */
    s->se[m] = s->a_div * s->se[m] + (1.f - s->a_div) * (float)ee;
    s->sd[m] = s->a_div * s->sd[m] + (1.f - s->a_div) * (float)ed;
    if (s->se[m] > 4.f * s->sd[m] + 1e-6f * (float)B) {   /* diverged: reset this mic's filters */
      memset(wm, 0, (size_t)R * L * sizeof(float));
      s->se[m] = s->sd[m];
      s->resets++;
    }
  }
  return underrun;
}

int nlms_taps(const aec_nlms* s) { return s->L; }
long nlms_resets(const aec_nlms* s) { return s->resets; }
float nlms_hold_fraction(const aec_nlms* s) { return s->total ? (float)s->held / (float)s->total : 0.f; }
