#include "doa_gcc.h"

#include <math.h>
#include <string.h>

#include "kfft.h"
#include "kstft.h"

#define ALIGN16(x) (((x) + 15u) & ~(size_t)15u)
#define PI_F 3.14159265358979f

struct doa_gcc {
  doa_gcc_cfg cfg;
  int M, P, K, N, L, k_lo, k_hi, G, n_el, n_az, frame, primed;
  float alpha, floor_db;
  int* pair_i; int* pair_j;
  kstft** stft;
  kfft* ifft;          /* size L = interp * N */
  kcpx* X;             /* [M][K] */
  kcpx* C;             /* [P][K] averaged PHAT cross spectra */
  kcpx* Cpad;          /* [L/2+1] */
  float* r;            /* [P][L] correlation (circular lags) */
  float* tau;          /* [G][P] TDOA in seconds of each grid point */
  int* lag;            /* [G][P] lag index into r (circular) */
  float* grid_az; float* grid_el; /* [G] */
  float* score;        /* [G] */
  float* tdoa_hat;     /* [P] */
  int max_lag;         /* in interpolated samples */
};

void doa_gcc_default_cfg(doa_gcc_cfg* c, int fs, int hop, int num_mics, int method) {
  memset(c, 0, sizeof(*c));
  c->fs = fs; c->hop = hop; c->num_mics = num_mics; c->method = method;
  c->f_lo_hz = 300.f; c->f_hi_hz = 4000.f; c->avg_tau_s = 0.25f; c->update_frames = 10; c->interp = 4;
  c->az_step_deg = 1.f; c->el_min_deg = 0.f; c->el_max_deg = 0.f; c->el_step_deg = 0.f; c->gate_db = 0.f;
  c->c_sound = 343.f;
}

static int n_el_of(const doa_gcc_cfg* c) {
  if (c->el_step_deg <= 0.f) return 1;
  return (int)floorf((c->el_max_deg - c->el_min_deg) / c->el_step_deg + 1e-3f) + 1;
}

static int cfg_ok(const doa_gcc_cfg* c) {
  return c && c->fs > 0 && c->hop > 0 && c->num_mics >= 2 && c->num_mics <= DOA_MAX_MICS && c->interp >= 1 &&
         c->az_step_deg > 0 && c->update_frames >= 1 && c->avg_tau_s > 0 && c->f_hi_hz > c->f_lo_hz;
}

size_t doa_gcc_mem_size(const doa_gcc_cfg* c) {
  if (!cfg_ok(c)) return 0;
  const size_t M = c->num_mics, P = M * (M - 1) / 2, K = c->hop + 1, N = 2 * c->hop, L = c->interp * N;
  const size_t G = (size_t)lroundf(360.f / c->az_step_deg) * n_el_of(c);
  return ALIGN16(sizeof(struct doa_gcc)) + 2 * ALIGN16(P * sizeof(int)) + ALIGN16(M * sizeof(kstft*)) +
         M * ALIGN16(kstft_mem_size(c->hop)) + ALIGN16(kfft_mem_size((int)L)) + ALIGN16(M * K * sizeof(kcpx)) +
         ALIGN16(P * K * sizeof(kcpx)) + ALIGN16((L / 2 + 1) * sizeof(kcpx)) + ALIGN16(P * L * sizeof(float)) +
         ALIGN16(G * P * sizeof(float)) + ALIGN16(G * P * sizeof(int)) + 3 * ALIGN16(G * sizeof(float)) +
         ALIGN16(P * sizeof(float));
}

doa_gcc* doa_gcc_init(void* mem, size_t size, const doa_gcc_cfg* c) {
  if (!cfg_ok(c) || !mem || size < doa_gcc_mem_size(c)) return NULL;
  unsigned char* p = (unsigned char*)mem;
  struct doa_gcc* s = (struct doa_gcc*)p;
  p += ALIGN16(sizeof(*s));
  s->cfg = *c;
  s->M = c->num_mics; s->P = s->M * (s->M - 1) / 2; s->K = c->hop + 1; s->N = 2 * c->hop; s->L = c->interp * s->N;
  s->n_az = (int)lroundf(360.f / c->az_step_deg); s->n_el = n_el_of(c); s->G = s->n_az * s->n_el;
  const size_t M = s->M, P = s->P, K = s->K, L = s->L, G = s->G;
  s->pair_i = (int*)p; p += ALIGN16(P * sizeof(int));
  s->pair_j = (int*)p; p += ALIGN16(P * sizeof(int));
  s->stft = (kstft**)p; p += ALIGN16(M * sizeof(kstft*));
  for (size_t m = 0; m < M; ++m) {
    s->stft[m] = kstft_init(c->hop, p, kstft_mem_size(c->hop));
    if (!s->stft[m]) return NULL;
    p += ALIGN16(kstft_mem_size(c->hop));
  }
  s->ifft = kfft_init((int)L, p, kfft_mem_size((int)L));
  if (!s->ifft) return NULL;
  p += ALIGN16(kfft_mem_size((int)L));
  s->X = (kcpx*)p; p += ALIGN16(M * K * sizeof(kcpx));
  s->C = (kcpx*)p; p += ALIGN16(P * K * sizeof(kcpx));
  s->Cpad = (kcpx*)p; p += ALIGN16((L / 2 + 1) * sizeof(kcpx));
  s->r = (float*)p; p += ALIGN16(P * L * sizeof(float));
  s->tau = (float*)p; p += ALIGN16(G * P * sizeof(float));
  s->lag = (int*)p; p += ALIGN16(G * P * sizeof(int));
  s->grid_az = (float*)p; p += ALIGN16(G * sizeof(float));
  s->grid_el = (float*)p; p += ALIGN16(G * sizeof(float));
  s->score = (float*)p; p += ALIGN16(G * sizeof(float));
  s->tdoa_hat = (float*)p;

  int q = 0;
  for (int i = 0; i < s->M; ++i)
    for (int j = i + 1; j < s->M; ++j) { s->pair_i[q] = i; s->pair_j[q] = j; ++q; }
  const float fs_up = (float)c->fs * (float)c->interp;
  float max_d = 0.f;
  for (int pq = 0; pq < s->P; ++pq) {
    float d2 = 0.f;
    for (int a = 0; a < 3; ++a) {
      const float dd = c->mic_xyz[s->pair_i[pq]][a] - c->mic_xyz[s->pair_j[pq]][a];
      d2 += dd * dd;
    }
    if (sqrtf(d2) > max_d) max_d = sqrtf(d2);
  }
  s->max_lag = (int)ceilf(max_d / c->c_sound * fs_up) + 1;
  if (s->max_lag > (int)L / 2 - 1) s->max_lag = (int)L / 2 - 1;
  for (int e = 0; e < s->n_el; ++e)
    for (int a = 0; a < s->n_az; ++a) {
      const int g = e * s->n_az + a;
      const float az = (float)a * c->az_step_deg, el = c->el_min_deg + (float)e * c->el_step_deg;
      s->grid_az[g] = az > 180.f ? az - 360.f : az;
      s->grid_el[g] = el;
      const float u[3] = {cosf(el * PI_F / 180.f) * cosf(az * PI_F / 180.f),
                          cosf(el * PI_F / 180.f) * sinf(az * PI_F / 180.f), sinf(el * PI_F / 180.f)};
      for (int pq = 0; pq < s->P; ++pq) {
        /* arrival time t_m = -(r_m . u)/c ; TDOA of pair = t_i - t_j; cross spectrum X_i X_j^* peaks at lag t_i - t_j */
        float ti = 0.f, tj = 0.f;
        for (int k = 0; k < 3; ++k) {
          ti -= c->mic_xyz[s->pair_i[pq]][k] * u[k];
          tj -= c->mic_xyz[s->pair_j[pq]][k] * u[k];
        }
        const float t = (ti - tj) / c->c_sound;
        s->tau[(size_t)g * P + pq] = t;
        int l = (int)lroundf(t * fs_up);
        s->lag[(size_t)g * P + pq] = l >= 0 ? l : l + (int)L;
      }
    }
  s->k_lo = (int)ceilf(c->f_lo_hz * (float)s->N / (float)c->fs);
  s->k_hi = (int)floorf(c->f_hi_hz * (float)s->N / (float)c->fs);
  if (s->k_lo < 1) s->k_lo = 1;
  if (s->k_hi > s->K - 1) s->k_hi = s->K - 1;
  s->alpha = expf(-(float)c->hop / (c->avg_tau_s * (float)c->fs));
  doa_gcc_reset(s);
  return s;
}

void doa_gcc_reset(doa_gcc* s) {
  for (int m = 0; m < s->M; ++m) kstft_reset(s->stft[m]);
  memset(s->C, 0, (size_t)s->P * s->K * sizeof(kcpx));
  s->frame = 0;
  s->primed = 0;
  s->floor_db = 1e9f;
}

static void gcc_of_pair(doa_gcc* s, int pq) {
  const int K = s->K, Lh = s->L / 2 + 1;
  memset(s->Cpad, 0, (size_t)Lh * sizeof(kcpx));
  const kcpx* c = s->C + (size_t)pq * K;
  for (int k = s->k_lo; k <= s->k_hi; ++k) {
    const float mag = sqrtf(c[k].r * c[k].r + c[k].i * c[k].i) + 1e-20f;   /* re-whiten the average */
    s->Cpad[k].r = c[k].r / mag;
    s->Cpad[k].i = c[k].i / mag;
  }
  kfft_inverse(s->ifft, s->Cpad, s->r + (size_t)pq * s->L);
}

int doa_gcc_process(doa_gcc* s, const float* const* mic, doa_est* out) {
  const int K = s->K, M = s->M;
  float e = 0.f;
  for (int m = 0; m < M; ++m) {
    kstft_analyze(s->stft[m], mic[m], s->X + (size_t)m * K);
    for (int k = s->k_lo; k <= s->k_hi; ++k) {
      const kcpx x = s->X[(size_t)m * K + k];
      e += x.r * x.r + x.i * x.i;
    }
  }
  const float edb = 10.f * log10f(e + 1e-20f);
  /* slow noise-floor tracker: fast down, slow up (~ +0.05 dB/frame) */
  s->floor_db = edb < s->floor_db ? edb : s->floor_db + 0.05f;
  const int active = s->cfg.gate_db <= 0.f || edb > s->floor_db + s->cfg.gate_db;
  if (active) {
    const float a = s->primed ? s->alpha : 0.f;
    for (int pq = 0; pq < s->P; ++pq) {
      const kcpx* xi = s->X + (size_t)s->pair_i[pq] * K;
      const kcpx* xj = s->X + (size_t)s->pair_j[pq] * K;
      kcpx* c = s->C + (size_t)pq * K;
      for (int k = s->k_lo; k <= s->k_hi; ++k) {
        float re = xi[k].r * xj[k].r + xi[k].i * xj[k].i;   /* X_i X_j^* */
        float im = xi[k].i * xj[k].r - xi[k].r * xj[k].i;
        const float mag = sqrtf(re * re + im * im) + 1e-20f;
        c[k].r = a * c[k].r + (1.f - a) * re / mag;
        c[k].i = a * c[k].i + (1.f - a) * im / mag;
      }
    }
    s->primed = 1;
  }
  s->frame++;
  if (s->frame % s->cfg.update_frames) return 0;
  out->valid = s->primed;
  if (!s->primed) { out->az_deg = out->el_deg = out->conf = 0.f; return 1; }
  for (int pq = 0; pq < s->P; ++pq) gcc_of_pair(s, pq);
  const size_t P = (size_t)s->P, L = (size_t)s->L;
  int best = 0;
  if (s->cfg.method == DOA_SRP_PHAT) {
    float bv = -1e30f;
    for (int g = 0; g < s->G; ++g) {
      float acc = 0.f;
      const int* lg = s->lag + (size_t)g * P;
      for (size_t pq = 0; pq < P; ++pq) acc += s->r[pq * L + lg[pq]];
      s->score[g] = acc;
      if (acc > bv) { bv = acc; best = g; }
    }
    /* confidence: peak SRP normalised by the number of pairs (GCC of a perfect PHAT source -> ~1) */
    out->conf = bv / (float)P * (float)L / (float)(s->k_hi - s->k_lo + 1) * 0.5f;
  } else {
    const float fs_up = (float)s->cfg.fs * (float)s->cfg.interp;
    for (size_t pq = 0; pq < P; ++pq) {
      const float* r = s->r + pq * L;
      int bl = 0; float bv = -1e30f;
      for (int l = -s->max_lag; l <= s->max_lag; ++l) {
        const float v = r[l >= 0 ? l : l + (int)L];
        if (v > bv) { bv = v; bl = l; }
      }
      s->tdoa_hat[pq] = (float)bl / fs_up;
    }
    float be = 1e30f;
    for (int g = 0; g < s->G; ++g) {
      float acc = 0.f;
      const float* t = s->tau + (size_t)g * P;
      for (size_t pq = 0; pq < P; ++pq) { const float d = t[pq] - s->tdoa_hat[pq]; acc += d * d; }
      s->score[g] = acc;
      if (acc < be) { be = acc; best = g; }
    }
    /* confidence: 1 / (1 + rms TDOA residual in interpolated samples) */
    out->conf = 1.f / (1.f + sqrtf(be / (float)P) * fs_up);
  }
  out->az_deg = s->grid_az[best];
  out->el_deg = s->grid_el[best];
  return 1;
}
