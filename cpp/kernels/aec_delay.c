#include "aec_delay.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "kstft.h"

#define ALIGN16(x) (((x) + 15u) & ~(size_t)15u)

struct dly_est {
  dly_est_cfg cfg;
  int K, B, L, hold_blocks;
  float lam, a_mu, act_e;
  kstft* sr;
  kstft* sc;
  kcpx* X;
  int* edge;        /* [B+1] bin edges */
  float* mur;       /* [B] running feature means */
  float* muc;
  float* fr;        /* [(L+1) * B] render feature ring (newest at head) */
  unsigned char* act;   /* [L+1] render activity ring */
  float* fc;        /* [B] capture features of this block */
  double* sxy;      /* [L+1] */
  double* sxx;
  double* syy;
  int head, filled, mu_init;
  int best, cand, cand_n, cur, locked, delay;
  float peak;
};

void dly_est_default_cfg(dly_est_cfg* c, int fs, int hop) {
  memset(c, 0, sizeof(*c));
  c->fs = fs; c->hop = hop;
  c->max_delay_ms = 500.f; c->bands = 24; c->fmin_hz = 200.f; c->fmax_hz = 7000.f;
  c->tau_s = 4.f; c->mean_tau_s = 1.f; c->thr = 0.3f; c->hold_s = 0.5f; c->min_step = 2; c->act_db = -60.f;
}

static int cfg_ok(const dly_est_cfg* c) {
  return c && c->fs > 0 && c->hop > 0 && c->max_delay_ms >= 0 && c->bands >= 4 && c->fmin_hz > 0 &&
         c->fmax_hz > c->fmin_hz && c->tau_s > 0 && c->mean_tau_s > 0 && c->thr >= 0 && c->thr < 1 &&
         c->hold_s >= 0 && c->min_step >= 1;
}

static int max_lag(const dly_est_cfg* c) { return (int)floorf(c->max_delay_ms * 1e-3f * (float)c->fs / (float)c->hop); }

size_t dly_est_mem_size(const dly_est_cfg* c) {
  if (!cfg_ok(c)) return 0;
  const size_t K = (size_t)c->hop + 1, B = (size_t)c->bands, L1 = (size_t)max_lag(c) + 1;
  return ALIGN16(sizeof(struct dly_est)) + 2 * ALIGN16(kstft_mem_size(c->hop)) + ALIGN16(K * sizeof(kcpx)) +
         ALIGN16((B + 1) * sizeof(int)) + 3 * ALIGN16(B * sizeof(float)) + ALIGN16(L1 * B * sizeof(float)) +
         ALIGN16(L1) + 3 * ALIGN16(L1 * sizeof(double));
}

dly_est* dly_est_init(void* mem, size_t size, const dly_est_cfg* c) {
  if (!cfg_ok(c) || !mem || size < dly_est_mem_size(c)) return NULL;
  unsigned char* p = (unsigned char*)mem;
  struct dly_est* s = (struct dly_est*)p;
  p += ALIGN16(sizeof(*s));
  memset(s, 0, sizeof(*s));
  s->cfg = *c;
  s->K = c->hop + 1;
  s->B = c->bands;
  s->L = max_lag(c);
  const size_t K = (size_t)s->K, B = (size_t)s->B, L1 = (size_t)s->L + 1, ks = kstft_mem_size(c->hop);
  s->sr = kstft_init(c->hop, p, ks); p += ALIGN16(ks);
  s->sc = kstft_init(c->hop, p, ks); p += ALIGN16(ks);
  if (!s->sr || !s->sc) return NULL;
  s->X = (kcpx*)p; p += ALIGN16(K * sizeof(kcpx));
  s->edge = (int*)p; p += ALIGN16((B + 1) * sizeof(int));
  s->mur = (float*)p; p += ALIGN16(B * sizeof(float));
  s->muc = (float*)p; p += ALIGN16(B * sizeof(float));
  s->fc = (float*)p; p += ALIGN16(B * sizeof(float));
  s->fr = (float*)p; p += ALIGN16(L1 * B * sizeof(float));
  s->act = p; p += ALIGN16(L1);
  s->sxy = (double*)p; p += ALIGN16(L1 * sizeof(double));
  s->sxx = (double*)p; p += ALIGN16(L1 * sizeof(double));
  s->syy = (double*)p;
  /* log-spaced band edges in bins; every band gets at least one bin */
  const float df = (float)c->fs / (2.f * (float)c->hop);
  const float fmax = fminf(c->fmax_hz, 0.95f * 0.5f * (float)c->fs);
  int prev = -1;
  for (int b = 0; b <= s->B; ++b) {
    const float f = c->fmin_hz * powf(fmax / c->fmin_hz, (float)b / (float)s->B);
    int k = (int)lroundf(f / df);
    if (k <= prev) k = prev + 1;
    if (k > s->K - 1) k = s->K - 1;
    s->edge[b] = k;
    prev = k;
  }
  const float bs = (float)c->hop / (float)c->fs;
  s->lam = expf(-bs / c->tau_s);
  s->a_mu = expf(-bs / c->mean_tau_s);
  /* activity threshold on the block energy: hop * 10^(act_db/10) */
  s->act_e = (float)c->hop * powf(10.f, c->act_db / 10.f);
  s->hold_blocks = (int)lroundf(c->hold_s / bs);
  dly_est_reset(s);
  return s;
}

void dly_est_reset(dly_est* s) {
  const size_t B = (size_t)s->B, L1 = (size_t)s->L + 1;
  kstft_reset(s->sr);
  kstft_reset(s->sc);
  memset(s->mur, 0, B * sizeof(float));
  memset(s->muc, 0, B * sizeof(float));
  memset(s->fr, 0, L1 * B * sizeof(float));
  memset(s->act, 0, L1);
  memset(s->sxy, 0, L1 * sizeof(double));
  memset(s->sxx, 0, L1 * sizeof(double));
  memset(s->syy, 0, L1 * sizeof(double));
  s->head = 0; s->filled = 0; s->mu_init = 0;
  s->best = 0; s->cand = -1; s->cand_n = 0; s->cur = 0; s->locked = 0; s->delay = 0; s->peak = 0.f;
}

static void band_feat(dly_est* s, kstft* st, const float* x, float* f) {
  kstft_analyze(st, x, s->X);
  for (int b = 0; b < s->B; ++b) {
    double e = 0.0;
    for (int k = s->edge[b]; k < s->edge[b + 1]; ++k) e += (double)s->X[k].r * s->X[k].r + (double)s->X[k].i * s->X[k].i;
    f[b] = logf((float)e + 1e-10f);
  }
}

int dly_est_process(dly_est* s, const float* render, const float* capture) {
  const int B = s->B, L1 = s->L + 1;
  /* render block activity (time domain) */
  double er = 0.0;
  for (int n = 0; n < s->cfg.hop; ++n) er += (double)render[n] * render[n];
  const int ract = er > (double)s->act_e;
  /* features; ring slot `head` holds the newest render block (lag 0) */
  s->head = (s->head + L1 - 1) % L1;
  float* frn = s->fr + (size_t)s->head * B;
  band_feat(s, s->sr, render, frn);
  band_feat(s, s->sc, capture, s->fc);
  if (!s->mu_init) {
    for (int b = 0; b < B; ++b) { s->mur[b] = frn[b]; s->muc[b] = s->fc[b]; }
    s->mu_init = 1;
  }
  /* mean removal: the render mean only follows active blocks (silence would drag it to the log floor) */
  for (int b = 0; b < B; ++b) {
    if (ract) s->mur[b] = s->a_mu * s->mur[b] + (1.f - s->a_mu) * frn[b];
    s->muc[b] = s->a_mu * s->muc[b] + (1.f - s->a_mu) * s->fc[b];
    frn[b] -= s->mur[b];
    s->fc[b] -= s->muc[b];
  }
  s->act[s->head] = (unsigned char)ract;
  if (s->filled < L1) s->filled++;
  double cc = 0.0;
  for (int b = 0; b < B; ++b) cc += (double)s->fc[b] * s->fc[b];
  /* per-lag recursive correlation, only where the render at t-l was active */
  int best = -1;
  double rbest = -2.0;
  for (int l = 0; l < s->filled; ++l) {
    const int slot = (s->head + l) % L1;
    if (s->act[slot]) {
      const float* fr = s->fr + (size_t)slot * B;
      double xy = 0.0, yy = 0.0;
      for (int b = 0; b < B; ++b) { xy += (double)s->fc[b] * fr[b]; yy += (double)fr[b] * fr[b]; }
      s->sxy[l] = s->lam * s->sxy[l] + xy;
      s->sxx[l] = s->lam * s->sxx[l] + cc;
      s->syy[l] = s->lam * s->syy[l] + yy;
    }
    if (s->sxx[l] > 0.0 && s->syy[l] > 0.0) {
      const double r = s->sxy[l] / sqrt(s->sxx[l] * s->syy[l]);
      if (r > rbest) { rbest = r; best = l; }
    }
  }
  if (best < 0) return 0;
  s->best = best;
  s->peak = (float)rbest;
  /* candidate tracking with hold and hysteresis */
  if (s->cand >= 0 && abs(best - s->cand) <= 1) s->cand_n++;
  else { s->cand = best; s->cand_n = 0; }
  if (rbest < s->cfg.thr || s->cand_n < s->hold_blocks) return 0;
  if (s->locked && abs(best - s->cur) < s->cfg.min_step) return 0;
  /* parabolic refinement around the best lag */
  float delta = 0.f;
  if (best > 0 && best < s->filled - 1) {
    const double rm = s->sxy[best - 1] / sqrt(s->sxx[best - 1] * s->syy[best - 1] + 1e-30);
    const double rp = s->sxy[best + 1] / sqrt(s->sxx[best + 1] * s->syy[best + 1] + 1e-30);
    const double den = rm - 2.0 * rbest + rp;
    if (den < 0.0) delta = (float)(0.5 * (rm - rp) / den);
    if (delta > 0.5f) delta = 0.5f;
    if (delta < -0.5f) delta = -0.5f;
  }
  const int d = (int)lroundf(((float)best + delta) * (float)s->cfg.hop);
  const int changed = !s->locked || d != s->delay;
  s->cur = best;
  s->delay = d < 0 ? 0 : d;
  s->locked = 1;
  return changed;
}

int dly_est_delay(const dly_est* s) { return s->delay; }
int dly_est_locked(const dly_est* s) { return s->locked; }
float dly_est_peak(const dly_est* s) { return s->peak; }
int dly_est_best_lag(const dly_est* s) { return s->best; }
int dly_est_max_lag(const dly_est* s) { return s->L; }
