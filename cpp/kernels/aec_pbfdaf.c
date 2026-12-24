#include "aec_pbfdaf.h"

#include <math.h>
#include <string.h>

#include "kfft.h"

#define ALIGN16(x) (((x) + 15u) & ~(size_t)15u)

struct pbfdaf {
  pbfdaf_cfg cfg;
  int B, N, K, P, M, R;
  int head;                 /* index of newest partition in the Xh ring */
  long blocks;              /* capture blocks processed (AUMDF rotation) */
  int fifo_count, fifo_rd;  /* render FIFO (blocks) */
  float avg_alpha;
  int   avg_init;
  kfft* fft;
  kcpx* W;                  /* [M][R][P][K] */
  kcpx* Xh;                 /* [R][P][K] ring over P */
  float* xbuf;              /* [R][N] last 2 blocks of reference */
  float* fifo;              /* [FIFO][R][B] */
  float* pw;                /* [K] reference power over the filter span */
  float* pavg;              /* [K] slow average of pw */
  float* tbuf;              /* [N] */
  kcpx* Y;                  /* [K] */
  kcpx* E;                  /* [K] */
  kcpx* G;                  /* [K] */
  /* vss state (allocated only when cfg.vss) */
  float *power;             /* [K] smoothed far-end power (speex units) */
  float *Eh, *Yh;           /* [M][K] slow averages of residual / echo-estimate spectra */
  float *Pey, *Pyy, *leak, *sum_adapt;   /* [M] */
  int   *adapted;           /* [M] */
  int   *bad;               /* [M] consecutive suspicious blocks */
  float *g2;                /* [M] echo-path power gain estimate for the bootstrap rate (<0: unset) */
  float *mu_k;              /* [K] */
  float *yb;                /* [B] echo estimate (time) */
  kcpx  *Ys;                /* [K] spectrum of [0, y] */
  long  resets;
  /* two-path state (allocated only when cfg.two_path) */
  kcpx  *Wf;                /* [M][R][P][K] foreground filter (produces the output) */
  float *dorig, *yf, *yb2;  /* [B] mic input, foreground / updated-background echo estimates */
  double *Davg1, *Davg2, *Dvar1, *Dvar2;   /* [M] */
  long  fg_updates, bg_resets;
};

static int partitions(const pbfdaf_cfg* c) {
  return (int)ceilf(c->filter_ms * 1e-3f * (float)c->fs / (float)c->block);
}

static int cfg_ok(const pbfdaf_cfg* c) {
  return c && c->block > 0 && c->num_mics > 0 && c->num_refs > 0 && c->fs > 0 && c->filter_ms > 0 &&
         c->mu > 0 && c->delta >= 0 && c->avg_tau_ms > 0 && partitions(c) > 0;
}

size_t pbfdaf_mem_size(const pbfdaf_cfg* c) {
  if (!cfg_ok(c)) return 0;
  const size_t B = c->block, N = 2 * B, K = B + 1, P = partitions(c), M = c->num_mics, R = c->num_refs;
  return ALIGN16(sizeof(struct pbfdaf)) + ALIGN16(kfft_mem_size((int)N)) + ALIGN16(M * R * P * K * sizeof(kcpx)) +
         ALIGN16(R * P * K * sizeof(kcpx)) + ALIGN16(R * N * sizeof(float)) +
         ALIGN16(PBFDAF_FIFO_BLOCKS * R * B * sizeof(float)) + 2 * ALIGN16(K * sizeof(float)) +
         ALIGN16(N * sizeof(float)) + 3 * ALIGN16(K * sizeof(kcpx)) +
         (c->vss ? 2 * ALIGN16(K * sizeof(float)) + 2 * ALIGN16(M * K * sizeof(float)) + 5 * ALIGN16(M * sizeof(float)) +
                       2 * ALIGN16(M * sizeof(int)) + ALIGN16(B * sizeof(float)) + ALIGN16(K * sizeof(kcpx))
                 : 0) +
         (c->two_path ? ALIGN16(M * R * P * K * sizeof(kcpx)) + 3 * ALIGN16(B * sizeof(float)) + 4 * ALIGN16(M * sizeof(double))
                      : 0);
}

int pbfdaf_init(void* mem, size_t size, const pbfdaf_cfg* c, pbfdaf** out) {
  if (!cfg_ok(c) || !mem || size < pbfdaf_mem_size(c) || !out) return PBFDAF_EINVAL;
  unsigned char* p = (unsigned char*)mem;
  struct pbfdaf* s = (struct pbfdaf*)p;
  p += ALIGN16(sizeof(*s));
  s->cfg = *c;
  s->B = c->block; s->N = 2 * c->block; s->K = c->block + 1; s->P = partitions(c);
  s->M = c->num_mics; s->R = c->num_refs;
  s->avg_alpha = expf(-(float)c->block / (c->avg_tau_ms * 1e-3f * (float)c->fs));
  const size_t B = s->B, N = s->N, K = s->K, P = s->P, M = s->M, R = s->R;
  s->fft = kfft_init((int)N, p, kfft_mem_size((int)N));
  if (!s->fft) return PBFDAF_EINVAL;
  p += ALIGN16(kfft_mem_size((int)N));
#define TAKE(ptr, type, count) ptr = (type*)p; p += ALIGN16((count) * sizeof(type))
  TAKE(s->W, kcpx, M * R * P * K);
  TAKE(s->Xh, kcpx, R * P * K);
  TAKE(s->xbuf, float, R * N);
  TAKE(s->fifo, float, PBFDAF_FIFO_BLOCKS * R * B);
  TAKE(s->pw, float, K);
  TAKE(s->pavg, float, K);
  TAKE(s->tbuf, float, N);
  TAKE(s->Y, kcpx, K);
  TAKE(s->E, kcpx, K);
  TAKE(s->G, kcpx, K);
  if (c->vss) {
    TAKE(s->power, float, K);
    TAKE(s->mu_k, float, K);
    TAKE(s->Eh, float, M * K);
    TAKE(s->Yh, float, M * K);
    TAKE(s->Pey, float, M);
    TAKE(s->Pyy, float, M);
    TAKE(s->leak, float, M);
    TAKE(s->sum_adapt, float, M);
    TAKE(s->adapted, int, M);
    TAKE(s->bad, int, M);
    TAKE(s->g2, float, M);
    TAKE(s->yb, float, B);
    TAKE(s->Ys, kcpx, K);
  }
  if (c->two_path) {
    TAKE(s->Wf, kcpx, M * R * P * K);
    TAKE(s->dorig, float, B);
    TAKE(s->yf, float, B);
    TAKE(s->yb2, float, B);
    TAKE(s->Davg1, double, M);
    TAKE(s->Davg2, double, M);
    TAKE(s->Dvar1, double, M);
    TAKE(s->Dvar2, double, M);
  }
#undef TAKE
  pbfdaf_reset(s);
  *out = s;
  return PBFDAF_OK;
}

void pbfdaf_reset(pbfdaf* s) {
  const size_t B = s->B, N = s->N, K = s->K, P = s->P, M = s->M, R = s->R;
  memset(s->W, 0, M * R * P * K * sizeof(kcpx));
  memset(s->Xh, 0, R * P * K * sizeof(kcpx));
  memset(s->xbuf, 0, R * N * sizeof(float));
  memset(s->fifo, 0, PBFDAF_FIFO_BLOCKS * R * B * sizeof(float));
  s->head = 0; s->fifo_count = 0; s->fifo_rd = 0; s->blocks = 0;
  memset(s->pavg, 0, K * sizeof(float));
  s->avg_init = 0;
  if (s->cfg.vss) {
    memset(s->power, 0, K * sizeof(float));
    memset(s->Eh, 0, M * K * sizeof(float));
    memset(s->Yh, 0, M * K * sizeof(float));
    for (size_t m = 0; m < M; ++m) {
      s->Pey[m] = s->Pyy[m] = 1.f; s->leak[m] = 0.f; s->sum_adapt[m] = 0.f; s->adapted[m] = 0; s->bad[m] = 0; s->g2[m] = -1.f;
    }
  }
  if (s->cfg.two_path) {
    memset(s->Wf, 0, M * R * P * K * sizeof(kcpx));
    for (size_t m = 0; m < M; ++m) s->Davg1[m] = s->Davg2[m] = s->Dvar1[m] = s->Dvar2[m] = 0.0;
  }
  s->resets = 0;
  s->fg_updates = s->bg_resets = 0;
}

long pbfdaf_fg_updates(const pbfdaf* s) { return s->fg_updates; }
long pbfdaf_bg_resets(const pbfdaf* s) { return s->bg_resets; }

long pbfdaf_resets(const pbfdaf* s) { return s->resets; }
float pbfdaf_leak(const pbfdaf* s, int m) { return s->cfg.vss ? s->leak[m] : 0.f; }

static void reset_mic(pbfdaf* s, int m) {
  memset(s->W + (size_t)m * s->R * s->P * s->K, 0, (size_t)s->R * s->P * s->K * sizeof(kcpx));
  memset(s->Eh + (size_t)m * s->K, 0, (size_t)s->K * sizeof(float));
  memset(s->Yh + (size_t)m * s->K, 0, (size_t)s->K * sizeof(float));
  s->Pey[m] = s->Pyy[m] = 1.f; s->leak[m] = 0.f; s->sum_adapt[m] = 0.f; s->adapted[m] = 0; s->bad[m] = 0; s->g2[m] = -1.f;
  if (s->cfg.two_path) {   /* full restart of this mic, foreground included */
    memset(s->Wf + (size_t)m * s->R * s->P * s->K, 0, (size_t)s->R * s->P * s->K * sizeof(kcpx));
    s->Davg1[m] = s->Davg2[m] = s->Dvar1[m] = s->Dvar2[m] = 0.0;
  }
  s->resets++;
}

int pbfdaf_partitions(const pbfdaf* s) { return s->P; }

int pbfdaf_push_render(pbfdaf* s, const float* const* ref) {
  int rc = PBFDAF_OK;
  if (s->fifo_count == PBFDAF_FIFO_BLOCKS) {           /* drop oldest */
    s->fifo_rd = (s->fifo_rd + 1) % PBFDAF_FIFO_BLOCKS;
    s->fifo_count--;
    rc = PBFDAF_REF_OVERFLOW;
  }
  const int wr = (s->fifo_rd + s->fifo_count) % PBFDAF_FIFO_BLOCKS;
  for (int r = 0; r < s->R; ++r)
    memcpy(s->fifo + ((size_t)wr * s->R + r) * s->B, ref[r], (size_t)s->B * sizeof(float));
  s->fifo_count++;
  return rc;
}

static inline kcpx* XH(pbfdaf* s, int r, int p) {     /* p = 0 newest */
  const int idx = (s->head - p + s->P) % s->P;
  return s->Xh + ((size_t)r * s->P + idx) * s->K;
}
static inline kcpx* WP(pbfdaf* s, int m, int r, int p) {
  return s->W + (((size_t)m * s->R + r) * s->P + p) * s->K;
}

/* background (adaptive) filter of mic m: (vss) step control and constrained update from the a-priori error d */
static void bg_update(pbfdaf* s, int m, float* d, int adapt, double See, double Syy, double Sey, double Sdd, float Sxx) {
  const int B = s->B, N = s->N, K = s->K, P = s->P;
  const float sp = (32768.f / (float)N) * (32768.f / (float)N), st2 = 32768.f * 32768.f;
  if (!adapt && !s->cfg.vss) return;
  /* E = FFT([0, e]) */
  memset(s->tbuf, 0, (size_t)B * sizeof(float));
  memcpy(s->tbuf + B, d, (size_t)B * sizeof(float));
  kfft_forward(s->fft, s->tbuf, s->E);

  float step_scale = s->cfg.mu;   /* fixed-mu mode: G / norm * mu */
  if (s->cfg.vss) {
    See *= st2; Syy *= st2; Sey *= st2; Sdd *= st2;
    /* divergence guard (mdf.c "screwed_up" analogue, per mic): non-finite or output >> input */
    if (!(isfinite(See) && isfinite(Syy))) {
      memset(d, 0, (size_t)B * sizeof(float));
      s->bad[m] += 50;
    } else if (See > 4.0 * (Sdd + N * 10000.0 / 64.0)) {
      s->bad[m]++;                     /* output much louder than input: maybe diverging */
    } else {
      s->bad[m] = 0;
    }
    if (s->bad[m] >= 50) { reset_mic(s, m); return; }
    if (!isfinite(See)) return;
    if (See < N * 100.0 / 64.0) See = N * 100.0 / 64.0;
    /* Y = FFT([0, y]) for the echo-estimate spectrum */
    memset(s->tbuf, 0, (size_t)B * sizeof(float));
    memcpy(s->tbuf + B, s->yb, (size_t)B * sizeof(float));
    kfft_forward(s->fft, s->tbuf, s->Ys);
    float* Eh = s->Eh + (size_t)m * K;
    float* Yh = s->Yh + (size_t)m * K;
    const float spec_avg = (float)B / (float)s->cfg.fs;
    double Pey = 1.0, Pyy = 1.0;
    for (int k = 0; k < K; ++k) {
      const float rf = (s->E[k].r * s->E[k].r + s->E[k].i * s->E[k].i) * sp;
      const float yf = (s->Ys[k].r * s->Ys[k].r + s->Ys[k].i * s->Ys[k].i) * sp;
      const double eh = rf - Eh[k], yh = yf - Yh[k];
      Pey += eh * yh;
      Pyy += yh * yh;
      Eh[k] = (1.f - spec_avg) * Eh[k] + spec_avg * rf;
      Yh[k] = (1.f - spec_avg) * Yh[k] + spec_avg * yf;
      s->mu_k[k] = rf;   /* stash Rf; Yf recomputed below */
    }
    Pyy = sqrt(Pyy);
    Pey = Pey / Pyy;
    const double beta0 = 2.0 * B / s->cfg.fs, beta_max = 0.5 * B / s->cfg.fs;
    double t = beta0 * Syy;
    if (t > beta_max * See) t = beta_max * See;
    const double alpha = t / See;
    s->Pey[m] = (float)((1.0 - alpha) * s->Pey[m] + alpha * Pey);
    s->Pyy[m] = (float)((1.0 - alpha) * s->Pyy[m] + alpha * Pyy);
    if (s->Pyy[m] < 1.f) s->Pyy[m] = 1.f;
    if (s->Pey[m] < 0.005f * s->Pyy[m]) s->Pey[m] = 0.005f * s->Pyy[m];   /* MIN_LEAK */
    if (s->Pey[m] > s->Pyy[m]) s->Pey[m] = s->Pyy[m];
    const float leak = s->Pey[m] / s->Pyy[m];
    s->leak[m] = leak;
    double RER = (0.0001 * Sxx + 3.0 * leak * Syy) / See;
    if (RER < Sey * Sey / (1.0 + See * Syy)) RER = Sey * Sey / (1.0 + See * Syy);
    if (RER > 0.5) RER = 0.5;
    if (!s->adapted[m] && s->sum_adapt[m] > (float)P && leak * Syy > 0.03 * Syy) s->adapted[m] = 1;
    if (s->adapted[m]) {
      for (int k = 0; k < K; ++k) {
        const float yf = (s->Ys[k].r * s->Ys[k].r + s->Ys[k].i * s->Ys[k].i) * sp;
        const float e = s->mu_k[k] + 1.f;
        float r = leak * yf;
        if (r > 0.5f * e) r = 0.5f * e;
        r = 0.7f * r + 0.3f * (float)RER * e;
        s->mu_k[k] = r / (e * (s->power[k] + 10.f));
      }
    } else {
      /* SpeexDSP: rate = min(.25 Sxx, .25 See) / See, i.e. it assumes an echo-path gain <= 1. Loud echo
       * paths (gain > 1, e.g. loudspeaker next to the mics) would bootstrap ~|h|^2 times slower, so the
       * far-end energy is scaled by g2 ~ |h|^2 = running minimum of See/Sxx over far-end-active blocks
       * (single-talk blocks give the minimum), drifting up slowly. Identical to SpeexDSP when g2 <= 1. */
      float rate = 0.f;
      if (Sxx > N * 1000.0 / 64.0) {
        const float ratio = (float)(See / Sxx);
        s->g2[m] = (s->g2[m] < 0.f || ratio < s->g2[m]) ? ratio : s->g2[m] * 1.002f;
        const double gx = Sxx * (s->g2[m] > 1.f ? s->g2[m] : 1.f);
        double tt = 0.25 * gx;
        if (tt > 0.25 * See) tt = 0.25 * See;
        rate = (float)(tt / See);
      }
      for (int k = 0; k < K; ++k) s->mu_k[k] = rate / (s->power[k] + 10.f);
      s->sum_adapt[m] += rate;
    }
    if (!adapt) return;
    /* speex update dW_p = prop_p * mu_k * X_p^* E (speex units), prop ~ uniform 1/P (sum .99) ->
     * in our units: mu_k * sp * 0.99/P * X_p^* E. Applied through the same constrained-gradient path. */
    for (int k = 0; k < K; ++k) s->mu_k[k] *= sp * 0.99f / (float)P;
    step_scale = 1.f;
  }
  for (int r = 0; r < s->R; ++r)
    for (int p = 0; p < P; ++p) {
      const kcpx* x = XH(s, r, p);
      for (int k = 0; k < K; ++k) {                              /* G = E X^* * step_k */
        const float g = s->cfg.vss ? s->mu_k[k] : 1.0f / s->pw[k];
        s->G[k].r = (s->E[k].r * x[k].r + s->E[k].i * x[k].i) * g;
        s->G[k].i = (s->E[k].i * x[k].r - s->E[k].r * x[k].i) * g;
      }
      if (!s->cfg.aumdf) {
        kfft_inverse(s->fft, s->G, s->tbuf);
        memset(s->tbuf + B, 0, (size_t)B * sizeof(float));      /* gradient constraint */
        kfft_forward(s->fft, s->tbuf, s->G);
      }
      kcpx* w = WP(s, m, r, p);
      for (int k = 0; k < K; ++k) {
        w[k].r += step_scale * s->G[k].r;
        w[k].i += step_scale * s->G[k].i;
      }
    }
  if (s->cfg.aumdf) {  /* SpeexDSP (aumdf = 1): constrain partition 0 and partition 1 + (count mod (P-1)) */
    const int k = P > 1 ? (s->cfg.aumdf < P - 1 ? s->cfg.aumdf : P - 1) : 0;   /* rotating partitions per block */
    for (int r = 0; r < s->R; ++r)
      for (int j = 0; j <= k; ++j) {
        kcpx* w = WP(s, m, r, j == 0 ? 0 : 1 + (int)((s->blocks * k + j - 1) % (P - 1)));
        kfft_inverse(s->fft, w, s->tbuf);
        memset(s->tbuf + B, 0, (size_t)B * sizeof(float));
        kfft_forward(s->fft, s->tbuf, w);
      }
  }
}

/* echo estimate of filter W (slice of mic m) on the current reference partitions -> out[B] */
static void echo_estimate(pbfdaf* s, const kcpx* Wm, float* out) {
  const int B = s->B, K = s->K, P = s->P;
  memset(s->Y, 0, (size_t)K * sizeof(kcpx));
  for (int r = 0; r < s->R; ++r)
    for (int p = 0; p < P; ++p) {
      const kcpx* w = Wm + ((size_t)r * P + p) * K;
      const kcpx* x = XH(s, r, p);
      for (int k = 0; k < K; ++k) {
        s->Y[k].r += w[k].r * x[k].r - w[k].i * x[k].i;
        s->Y[k].i += w[k].r * x[k].i + w[k].i * x[k].r;
      }
    }
  kfft_inverse(s->fft, s->Y, s->tbuf);
  if (out != s->tbuf + B) memcpy(out, s->tbuf + B, (size_t)B * sizeof(float));
}

/* two-path output of mic m (SpeexDSP mdf.c TWO_PATH, per mic): the foreground filter produces the output; the
 * background replaces it when its residual is significantly lower, and is restored from it when significantly
 * higher (energy difference tested against its variance on two time scales). d <- dorig - y_out. */
static void two_path(pbfdaf* s, int m, float* d) {
  const int B = s->B, N = s->N;
  const size_t w_per_mic = (size_t)s->R * s->P * s->K;
  kcpx* Wb = s->W + (size_t)m * w_per_mic;
  kcpx* Wf = s->Wf + (size_t)m * w_per_mic;
  echo_estimate(s, Wf, s->yf);
  echo_estimate(s, Wb, s->yb2);                      /* background after this block's update */
  double Sff = 0.0, See = 0.0, Dbf = 10.0 / (32768.0 * 32768.0);   /* mdf.c "+10" in its int16 units */
  for (int n = 0; n < B; ++n) {
    const double ef = (double)s->dorig[n] - s->yf[n], eb = (double)s->dorig[n] - s->yb2[n], df = (double)s->yf[n] - s->yb2[n];
    Sff += ef * ef; See += eb * eb; Dbf += df * df;
  }
  const double D = Sff - See;
  s->Davg1[m] = 0.6 * s->Davg1[m] + 0.4 * D;
  s->Davg2[m] = 0.85 * s->Davg2[m] + 0.15 * D;
  s->Dvar1[m] = 0.36 * s->Dvar1[m] + 0.16 * Sff * Dbf;
  s->Dvar2[m] = 0.7225 * s->Dvar2[m] + 0.0225 * Sff * Dbf;
  const double a1 = s->Davg1[m], a2 = s->Davg2[m];
  const int upd_fg = D * fabs(D) > Sff * Dbf || a1 * fabs(a1) > 0.5 * s->Dvar1[m] || a2 * fabs(a2) > 0.25 * s->Dvar2[m];
  if (upd_fg) {
    memcpy(Wf, Wb, w_per_mic * sizeof(kcpx));
    s->Davg1[m] = s->Davg2[m] = s->Dvar1[m] = s->Dvar2[m] = 0.0;
    s->fg_updates++;
    for (int n = 0; n < B; ++n) {                  /* Hann cross-fade foreground -> background over the block */
      const float r = 0.5f - 0.5f * cosf(2.f * 3.14159265f * (float)n / (float)N);
      d[n] = s->dorig[n] - ((1.f - r) * s->yf[n] + r * s->yb2[n]);
    }
    return;
  }
  if (-D * fabs(D) > 4.0 * Sff * Dbf || -a1 * fabs(a1) > 4.0 * s->Dvar1[m] || -a2 * fabs(a2) > 4.0 * s->Dvar2[m]) {
    memcpy(Wb, Wf, w_per_mic * sizeof(kcpx));              /* background diverged / disturbed: back-track */
    s->Davg1[m] = s->Davg2[m] = s->Dvar1[m] = s->Dvar2[m] = 0.0;
    s->bg_resets++;
  }
  for (int n = 0; n < B; ++n) d[n] = s->dorig[n] - s->yf[n];
}

int pbfdaf_process_capture(pbfdaf* s, float* const* mic, int dt_hint) {
  const int B = s->B, N = s->N, K = s->K, P = s->P;
  int rc = PBFDAF_OK, adapt = dt_hint != 1;
  /* 1. consume one render block -> newest reference partition */
  s->head = (s->head + 1) % P;
  for (int r = 0; r < s->R; ++r) {
    float* xb = s->xbuf + (size_t)r * N;
    memmove(xb, xb + B, (size_t)B * sizeof(float));
    if (s->fifo_count > 0)
      memcpy(xb + B, s->fifo + ((size_t)s->fifo_rd * s->R + r) * B, (size_t)B * sizeof(float));
    else
      memset(xb + B, 0, (size_t)B * sizeof(float));
    kfft_forward(s->fft, xb, XH(s, r, 0));
  }
  if (s->fifo_count > 0) {
    s->fifo_rd = (s->fifo_rd + 1) % PBFDAF_FIFO_BLOCKS;
    s->fifo_count--;
  } else {
    rc = PBFDAF_REF_UNDERRUN;
    adapt = 0;
  }
  /* 2. normaliser: reference power over the filter span per bin, and its slow average */
  float mean = 0.f;
  for (int k = 0; k < K; ++k) {
    float acc = 0.f;
    for (int r = 0; r < s->R; ++r)
      for (int p = 0; p < P; ++p) {
        const kcpx x = XH(s, r, p)[k];
        acc += x.r * x.r + x.i * x.i;
      }
    s->pw[k] = acc;
    s->pavg[k] = s->avg_init ? s->avg_alpha * s->pavg[k] + (1.f - s->avg_alpha) * acc : acc;
    mean += acc;
  }
  s->avg_init = 1;
  mean /= (float)K;
  for (int k = 0; k < K; ++k) s->pw[k] += s->cfg.delta * s->pavg[k] + 1e-4f * mean + 1e-12f;  /* pw := norm */

  /* 3. vss: far-end statistics shared by all mics, kept in SpeexDSP units (samples x32768, FFT scaled 1/N)
   *    so that the absolute floors of mdf.c (+1, +10, N*1000/64, N*100/64) keep their meaning. */
  const float sp = (32768.f / (float)N) * (32768.f / (float)N), st2 = 32768.f * 32768.f;
  float Sxx = 0.f;
  if (s->cfg.vss) {
    const float ss = 0.35f / (float)P;
    for (int k = 0; k < K; ++k) {
      float xf = 0.f;
      for (int r = 0; r < s->R; ++r) { const kcpx x = XH(s, r, 0)[k]; xf += x.r * x.r + x.i * x.i; }
      s->power[k] = (1.f - ss) * s->power[k] + 1.f + ss * xf * sp;
    }
    for (int r = 0; r < s->R; ++r) {
      const float* xb = s->xbuf + (size_t)r * N + B;
      for (int n = 0; n < B; ++n) Sxx += xb[n] * xb[n];
    }
    Sxx *= st2;
  }

  /* 4. per mic: background echo estimate and a-priori error, (vss) step control, constrained update;
   *    two-path: the output comes from the foreground filter (see two_path()) */
  for (int m = 0; m < s->M; ++m) {
    float* d = mic[m];
    if (s->cfg.two_path) memcpy(s->dorig, d, (size_t)B * sizeof(float));
    echo_estimate(s, WP(s, m, 0, 0), s->tbuf + B);   /* in place: tbuf[B..N) = y */
    double See = 0.0, Syy = 0.0, Sey = 0.0, Sdd = 0.0;
    if (s->cfg.vss) memcpy(s->yb, s->tbuf + B, (size_t)B * sizeof(float));
    for (int n = 0; n < B; ++n) {
      const float y = s->tbuf[B + n];
      Sdd += (double)d[n] * d[n];
      d[n] -= y;                                                    /* e = d - y, in place */
      See += (double)d[n] * d[n];
      Syy += (double)y * y;
      Sey += (double)d[n] * y;
    }
    bg_update(s, m, d, adapt, See, Syy, Sey, Sdd, Sxx);
    if (s->cfg.two_path) two_path(s, m, d);
  }
  s->blocks++;
  return rc;
}
