#include "bf_mvdr.h"

#include <math.h>
#include <string.h>

#include "kstft.h"

#define ALIGN16(x) (((x) + 15u) & ~(size_t)15u)
#define PI_F 3.14159265358979f

struct bf_mvdr {
  bf_cfg cfg;
  int M, K, frame, steer_set, k_wng, noise_pushed, min_len, min_cnt, init_frames;
  float alpha, alpha_n, cur_az, cur_el;
  double wng_acc, spp_acc; long wng_n, spp_n, fallbacks;
  kstft** stft;   /* [M] mic analysis */
  kstft** nstft;  /* [M] oracle-noise analysis */
  kstft* syn;
  kcpx* X;    /* [M][K] */
  kcpx* Xn;   /* [M][K] oracle noise spectra */
  kcpx* d;    /* [K][M] steering */
  kcpx* R;    /* [K][M][M] mixture covariance (lower triangle) */
  kcpx* Rn;   /* [K][M][M] noise covariance (lower triangle) */
  kcpx* W;    /* [K][M] */
  kcpx* V;    /* [K][M] principal generalized eigenvector (RTF) */
  kcpx* H;    /* [K][M] current RTF estimate (ref element 1) */
  kcpx* Lc;   /* [M][M] Cholesky factor scratch */
  kcpx* A;    /* [M][M] matrix scratch */
  kcpx* z;    /* [M] */
  kcpx* b;    /* [M] */
  kcpx* Y;    /* [K] */
  float* S; float* Smin; float* Stmp; float* p;   /* [K] MCRA state */
};

void bf_default_cfg(bf_cfg* c, int fs, int hop, int num_mics, int method) {
  memset(c, 0, sizeof(*c));
  c->fs = fs; c->hop = hop; c->num_mics = num_mics; c->method = method; c->ref_mic = 0;
  c->cov_tau_s = 0.5f; c->loading = 0.05f; c->w_update = 1; c->c_sound = 343.f;
  c->sd_mu = 1e-2f; c->wng_min_db = -10.f;
  c->noise_mode = BF_NOISE_SPP; c->rtf_iters = 2; c->rtf_min_lambda = 2.f; c->noise_tau_s = 1.0f; c->spp_delta = 5.f; c->min_win_s = 1.5f; c->init_s = 0.25f;
}

static int cfg_ok(const bf_cfg* c) {
  return c && c->fs > 0 && c->hop > 0 && c->num_mics >= 1 && c->num_mics <= BF_MAX_MICS && c->ref_mic >= 0 &&
         c->ref_mic < c->num_mics && c->cov_tau_s > 0 && c->loading >= 0 && c->w_update >= 1 &&
         c->method >= BF_DAS && c->method <= BF_GEV && c->rtf_iters >= 1 && c->rtf_min_lambda >= 1 && c->sd_mu > 0 && c->noise_tau_s > 0 &&
         c->spp_delta > 1 && c->min_win_s > 0 && c->init_s >= 0 &&
         (c->noise_mode == BF_NOISE_SPP || c->noise_mode == BF_NOISE_ORACLE || c->noise_mode == BF_NOISE_MASK);
}

size_t bf_mem_size(const bf_cfg* c) {
  if (!cfg_ok(c)) return 0;
  const size_t M = c->num_mics, K = c->hop + 1;
  return ALIGN16(sizeof(struct bf_mvdr)) + 2 * ALIGN16(M * sizeof(kstft*)) + (2 * M + 1) * ALIGN16(kstft_mem_size(c->hop)) +
         ALIGN16(M * K * sizeof(kcpx)) * 6 + 2 * ALIGN16(K * M * M * sizeof(kcpx)) + 2 * ALIGN16(M * M * sizeof(kcpx)) +
         2 * ALIGN16(M * sizeof(kcpx)) + ALIGN16(K * sizeof(kcpx)) + 4 * ALIGN16(K * sizeof(float));
}

bf_mvdr* bf_init(void* mem, size_t size, const bf_cfg* c) {
  if (!cfg_ok(c) || !mem || size < bf_mem_size(c)) return NULL;
  unsigned char* p = (unsigned char*)mem;
  struct bf_mvdr* s = (struct bf_mvdr*)p;
  p += ALIGN16(sizeof(*s));
  memset(s, 0, sizeof(*s));
  s->cfg = *c;
  s->M = c->num_mics;
  s->K = c->hop + 1;
  const size_t M = s->M, K = s->K;
  s->stft = (kstft**)p; p += ALIGN16(M * sizeof(kstft*));
  s->nstft = (kstft**)p; p += ALIGN16(M * sizeof(kstft*));
  for (size_t m = 0; m < 2 * M + 1; ++m) {
    kstft* st = kstft_init(c->hop, p, kstft_mem_size(c->hop));
    if (!st) return NULL;
    if (m < M) s->stft[m] = st; else if (m < 2 * M) s->nstft[m - M] = st; else s->syn = st;
    p += ALIGN16(kstft_mem_size(c->hop));
  }
  s->X = (kcpx*)p; p += ALIGN16(M * K * sizeof(kcpx));
  s->Xn = (kcpx*)p; p += ALIGN16(M * K * sizeof(kcpx));
  s->d = (kcpx*)p; p += ALIGN16(M * K * sizeof(kcpx));
  s->W = (kcpx*)p; p += ALIGN16(M * K * sizeof(kcpx));
  s->V = (kcpx*)p; p += ALIGN16(M * K * sizeof(kcpx));
  s->H = (kcpx*)p; p += ALIGN16(M * K * sizeof(kcpx));
  s->R = (kcpx*)p; p += ALIGN16(K * M * M * sizeof(kcpx));
  s->Rn = (kcpx*)p; p += ALIGN16(K * M * M * sizeof(kcpx));
  s->Lc = (kcpx*)p; p += ALIGN16(M * M * sizeof(kcpx));
  s->A = (kcpx*)p; p += ALIGN16(M * M * sizeof(kcpx));
  s->z = (kcpx*)p; p += ALIGN16(M * sizeof(kcpx));
  s->b = (kcpx*)p; p += ALIGN16(M * sizeof(kcpx));
  s->Y = (kcpx*)p; p += ALIGN16(K * sizeof(kcpx));
  s->S = (float*)p; p += ALIGN16(K * sizeof(float));
  s->Smin = (float*)p; p += ALIGN16(K * sizeof(float));
  s->Stmp = (float*)p; p += ALIGN16(K * sizeof(float));
  s->p = (float*)p;
  s->alpha = expf(-(float)c->hop / (c->cov_tau_s * (float)c->fs));
  s->alpha_n = expf(-(float)c->hop / (c->noise_tau_s * (float)c->fs));
  s->k_wng = (int)ceilf(200.f * 2.f * (float)c->hop / (float)c->fs);
  s->min_len = (int)ceilf(c->min_win_s * (float)c->fs / (float)c->hop);
  s->init_frames = (int)ceilf(c->init_s * (float)c->fs / (float)c->hop);
  bf_reset(s);
  bf_set_steer(s, 0.f, 0.f);
  return s;
}

/* ------------------------------------------------------------------ steering-dependent fixed weights */
static void das_weights(bf_mvdr* s, int k) {
  const kcpx* dk = s->d + (size_t)k * s->M;
  kcpx* wk = s->W + (size_t)k * s->M;
  for (int m = 0; m < s->M; ++m) { wk[m].r = dk[m].r / s->M; wk[m].i = dk[m].i / s->M; }
}

static void ref_weights(bf_mvdr* s, int k) {   /* pass the reference mic through */
  kcpx* wk = s->W + (size_t)k * s->M;
  for (int m = 0; m < s->M; ++m) { wk[m].r = m == s->cfg.ref_mic ? 1.f : 0.f; wk[m].i = 0.f; }
}

void bf_reset(bf_mvdr* s) {
  for (int m = 0; m < s->M; ++m) { kstft_reset(s->stft[m]); kstft_reset(s->nstft[m]); }
  kstft_reset(s->syn);
  memset(s->R, 0, (size_t)s->K * s->M * s->M * sizeof(kcpx));
  memset(s->Rn, 0, (size_t)s->K * s->M * s->M * sizeof(kcpx));
  for (size_t i = 0; i < (size_t)s->K * s->M; ++i) {
    s->V[i].r = s->H[i].r = (i % s->M) == (size_t)s->cfg.ref_mic ? 1.f : 0.f;
    s->V[i].i = s->H[i].i = 0.f;
  }
  for (int k = 0; k < s->K; ++k) { s->S[k] = 0.f; s->Smin[k] = 0.f; s->Stmp[k] = 0.f; s->p[k] = 0.f; }
  s->frame = 0; s->min_cnt = 0; s->noise_pushed = 0;
  s->wng_acc = 0.0; s->wng_n = 0; s->spp_acc = 0.0; s->spp_n = 0; s->fallbacks = 0;
  /* data-dependent methods start as DAS (MVDR/MPDR) or ref passthrough (Souden) until statistics exist */
  if (s->steer_set)
    for (int k = 0; k < s->K; ++k) {
      if (s->cfg.method == BF_MVDR_SOUDEN || s->cfg.method == BF_MVDR_RTF || s->cfg.method == BF_GEV) ref_weights(s, k);
      else if (s->cfg.method != BF_SD) das_weights(s, k);
    }
}

int bf_bins(const bf_mvdr* s) { return s->K; }

/* Cholesky of the Hermitian lower triangle of A plus `load` on the diagonal: A + load I = L L^H. */
static int chol_factor(int M, const kcpx* A, float load, kcpx* Lc) {
  for (int i = 0; i < M; ++i)
    for (int j = 0; j <= i; ++j) {
      double sr = A[i * M + j].r, si = A[i * M + j].i;
      if (i == j) { sr += load; si = 0.0; }
      for (int k = 0; k < j; ++k) {   /* s -= L[i,k] conj(L[j,k]) */
        const kcpx a = Lc[i * M + k], bb = Lc[j * M + k];
        sr -= (double)a.r * bb.r + (double)a.i * bb.i;
        si -= (double)a.i * bb.r - (double)a.r * bb.i;
      }
      if (i == j) {
        if (!(sr > 1e-30)) return -1;
        Lc[i * M + i].r = (float)sqrt(sr);
        Lc[i * M + i].i = 0.f;
      } else {
        const double dj = Lc[j * M + j].r;
        Lc[i * M + j].r = (float)(sr / dj);
        Lc[i * M + j].i = (float)(si / dj);
      }
    }
  return 0;
}

/* solve L L^H x = b */
static void chol_subst(int M, const kcpx* Lc, const kcpx* b, kcpx* x) {
  for (int i = 0; i < M; ++i) {
    double yr = b[i].r, yi = b[i].i;
    for (int k = 0; k < i; ++k) {
      const kcpx l = Lc[i * M + k], y = x[k];
      yr -= (double)l.r * y.r - (double)l.i * y.i;
      yi -= (double)l.r * y.i + (double)l.i * y.r;
    }
    x[i].r = (float)(yr / Lc[i * M + i].r);
    x[i].i = (float)(yi / Lc[i * M + i].r);
  }
  for (int i = M - 1; i >= 0; --i) {
    double xr = x[i].r, xi = x[i].i;
    for (int k = i + 1; k < M; ++k) {   /* L^H[i,k] = conj(L[k,i]) */
      const kcpx l = Lc[k * M + i], y = x[k];
      xr -= (double)l.r * y.r + (double)l.i * y.i;
      xi -= (double)l.r * y.i - (double)l.i * y.r;
    }
    x[i].r = (float)(xr / Lc[i * M + i].r);
    x[i].i = (float)(xi / Lc[i * M + i].r);
  }
}

/* y = A x for Hermitian A stored as lower triangle */
static void herm_matvec(int M, const kcpx* A, const kcpx* x, kcpx* y) {
  for (int i = 0; i < M; ++i) {
    double yr = 0.0, yi = 0.0;
    for (int j = 0; j < M; ++j) {
      const kcpx a = j <= i ? A[i * M + j] : (kcpx){A[j * M + i].r, -A[j * M + i].i};
      yr += (double)a.r * x[j].r - (double)a.i * x[j].i;
      yi += (double)a.r * x[j].i + (double)a.i * x[j].r;
    }
    y[i].r = (float)yr;
    y[i].i = (float)yi;
  }
}

static float trace_load(const kcpx* R, int M, float rel) {
  float tr = 0.f;
  for (int i = 0; i < M; ++i) tr += R[i * M + i].r;
  return rel * tr / (float)M + 1e-12f;
}

/* w = z / (d^H z) after z = (R + load I)^-1 d; returns -1 on failure (weights untouched). */
static int mvdr_from(bf_mvdr* s, int k, const kcpx* R, float load) {
  const int M = s->M;
  kcpx* dk = s->d + (size_t)k * M;
  kcpx* wk = s->W + (size_t)k * M;
  if (chol_factor(M, R, load, s->Lc) != 0) return -1;
  chol_subst(M, s->Lc, dk, s->z);
  double den_r = 0.0, den_i = 0.0;   /* d^H z */
  for (int m = 0; m < M; ++m) {
    den_r += (double)dk[m].r * s->z[m].r + (double)dk[m].i * s->z[m].i;
    den_i += (double)dk[m].r * s->z[m].i - (double)dk[m].i * s->z[m].r;
  }
  const double dd = den_r * den_r + den_i * den_i;
  if (!(dd > 1e-30)) return -1;
  for (int m = 0; m < M; ++m) {
    wk[m].r = (float)((s->z[m].r * den_r + s->z[m].i * den_i) / dd);
    wk[m].i = (float)((s->z[m].i * den_r - s->z[m].r * den_i) / dd);
  }
  return 0;
}

static float wng_db_bin(const bf_mvdr* s, int k) {
  float nr = 0.f, ni = 0.f, ww = 0.f;
  for (int m = 0; m < s->M; ++m) {
    const kcpx w = s->W[(size_t)k * s->M + m], d = s->d[(size_t)k * s->M + m];
    nr += w.r * d.r + w.i * d.i;
    ni += w.r * d.i - w.i * d.r;
    ww += w.r * w.r + w.i * w.i;
  }
  return 10.f * log10f((nr * nr + ni * ni + 1e-20f) / (ww + 1e-20f));
}

static void sd_weights(bf_mvdr* s, int k) {
  const bf_cfg* c = &s->cfg;
  const int M = s->M;
  const float f = (float)k * (float)c->fs / (float)(2 * c->hop);
  for (int i = 0; i < M; ++i)
    for (int j = 0; j <= i; ++j) {
      float dx = c->mic_xyz[i][0] - c->mic_xyz[j][0], dy = c->mic_xyz[i][1] - c->mic_xyz[j][1],
            dz = c->mic_xyz[i][2] - c->mic_xyz[j][2];
      const float x = 2.f * PI_F * f * sqrtf(dx * dx + dy * dy + dz * dz) / c->c_sound;
      s->A[i * M + j].r = x < 1e-6f ? 1.f : sinf(x) / x;
      s->A[i * M + j].i = 0.f;
    }
  float mu = c->sd_mu;
  for (int it = 0; it < 40; ++it, mu *= 2.f) {
    if (mvdr_from(s, k, s->A, mu) == 0 && wng_db_bin(s, k) >= c->wng_min_db) return;
  }
  das_weights(s, k);   /* mu -> inf limit of the superdirective solution */
  s->fallbacks++;
}

void bf_set_steer(bf_mvdr* s, float az, float el) {
  if (s->steer_set && fabsf(az - s->cur_az) < 1e-3f && fabsf(el - s->cur_el) < 1e-3f) return;
  const int first = !s->steer_set;
  s->steer_set = 1; s->cur_az = az; s->cur_el = el;
  const bf_cfg* c = &s->cfg;
  const float u[3] = {cosf(el * PI_F / 180.f) * cosf(az * PI_F / 180.f),
                      cosf(el * PI_F / 180.f) * sinf(az * PI_F / 180.f), sinf(el * PI_F / 180.f)};
  float t[BF_MAX_MICS];
  for (int m = 0; m < s->M; ++m) {
    t[m] = 0.f;
    for (int a = 0; a < 3; ++a) t[m] -= c->mic_xyz[m][a] * u[a];
    t[m] /= c->c_sound;
  }
  const float tr = t[c->ref_mic];
  for (int k = 0; k < s->K; ++k) {
    const float f = (float)k * (float)c->fs / (float)(2 * c->hop);
    for (int m = 0; m < s->M; ++m) {
      const float ph = -2.f * PI_F * f * (t[m] - tr);   /* d_m = exp(-j 2 pi f (t_m - t_ref)) */
      s->d[(size_t)k * s->M + m].r = cosf(ph);
      s->d[(size_t)k * s->M + m].i = sinf(ph);
    }
  }
  for (int k = 0; k < s->K; ++k) {
    if (c->method == BF_DAS) das_weights(s, k);
    else if (c->method == BF_SD) sd_weights(s, k);
    else if (first && (c->method == BF_MVDR_SOUDEN || c->method == BF_MVDR_RTF || c->method == BF_GEV)) ref_weights(s, k);
    else if (first) das_weights(s, k);
  }
}

/* ------------------------------------------------------------------ statistics */
static void cov_update(kcpx* R, const kcpx* X, int M, int K, int k, float a) {
  for (int i = 0; i < M; ++i) {
    const kcpx xi = X[(size_t)i * K + k];
    for (int j = 0; j <= i; ++j) {   /* lower triangle: R_ij = x_i x_j^* */
      const kcpx xj = X[(size_t)j * K + k];
      R[i * M + j].r = a * R[i * M + j].r + (1.f - a) * (xi.r * xj.r + xi.i * xj.i);
      R[i * M + j].i = a * R[i * M + j].i + (1.f - a) * (xi.i * xj.r - xi.r * xj.i);
    }
  }
}

void bf_push_noise(bf_mvdr* s, const float* const* noise) {
  const int M = s->M, K = s->K;
  for (int m = 0; m < M; ++m) kstft_analyze(s->nstft[m], noise[m], s->Xn + (size_t)m * K);
  s->noise_pushed = 1;
}

void bf_push_mask(bf_mvdr* s, const float* presence) {
  double acc = 0.0;
  for (int k = 0; k < s->K; ++k) {
    float v = presence[k];
    v = v < 0.f ? 0.f : v > 1.f ? 1.f : v;
    s->p[k] = v;
    acc += v;
  }
  s->spp_acc += acc / s->K; s->spp_n++;
}

/* MCRA speech presence per bin from the mic-averaged periodogram (Cohen & Berdugo 2002, simplified). */
static void spp_update(bf_mvdr* s) {
  const int M = s->M, K = s->K;
  const float a_s = 0.8f, a_p = 0.2f;
  const int init = s->frame < s->init_frames;
  int new_win = 0;
  if (++s->min_cnt >= s->min_len) { s->min_cnt = 0; new_win = 1; }
  double acc = 0.0;
  for (int k = 0; k < K; ++k) {
    float P = 0.f;
    for (int m = 0; m < M; ++m) { const kcpx x = s->X[(size_t)m * K + k]; P += x.r * x.r + x.i * x.i; }
    P /= (float)M;
    if (s->frame == 0) { s->S[k] = P; s->Smin[k] = P; s->Stmp[k] = P; }
    else s->S[k] = a_s * s->S[k] + (1.f - a_s) * P;
    if (s->S[k] < s->Smin[k]) s->Smin[k] = s->S[k];
    if (s->S[k] < s->Stmp[k]) s->Stmp[k] = s->S[k];
    if (new_win) { s->Smin[k] = s->Stmp[k] < s->S[k] ? s->Stmp[k] : s->S[k]; s->Stmp[k] = s->S[k]; }
    const float I = (!init && s->S[k] > s->cfg.spp_delta * (s->Smin[k] + 1e-20f)) ? 1.f : 0.f;
    s->p[k] = a_p * s->p[k] + (1.f - a_p) * I;
    acc += s->p[k];
  }
  s->spp_acc += acc / K; s->spp_n++;
}

void bf_process(bf_mvdr* s, const float* const* mic, float* out) {
  bf_analyze(s, mic);
  kstft_synthesize(s->syn, s->Y, out);
}

const kcpx* bf_beam_spectrum(const bf_mvdr* s) { return s->Y; }
const kcpx* bf_mic_spectrum(const bf_mvdr* s, int m) { return s->X + (size_t)m * s->K; }
void bf_synthesize(bf_mvdr* s, const kcpx* Y, float* out) { kstft_synthesize(s->syn, Y, out); }

void bf_analyze(bf_mvdr* s, const float* const* mic) {
  const int M = s->M, K = s->K;
  const bf_cfg* c = &s->cfg;
  for (int m = 0; m < M; ++m) kstft_analyze(s->stft[m], mic[m], s->X + (size_t)m * K);
  const int data_dep = c->method == BF_MPDR || c->method == BF_MVDR || c->method == BF_MVDR_SOUDEN ||
                       c->method == BF_MVDR_RTF || c->method == BF_GEV;
  const int need_ry = c->method == BF_MPDR || c->method == BF_MVDR_SOUDEN || c->method == BF_MVDR_RTF || c->method == BF_GEV;
  const int need_rn = c->method == BF_MVDR || c->method == BF_MVDR_SOUDEN || c->method == BF_MVDR_RTF || c->method == BF_GEV;
  const int oracle = c->noise_mode == BF_NOISE_ORACLE;
  if (need_rn && c->noise_mode == BF_NOISE_SPP) spp_update(s);   /* BF_NOISE_MASK: p[] set by bf_push_mask() */
  if (data_dep) {
    const float a = s->frame == 0 ? 0.f : s->alpha;
    const int upd = (s->frame % c->w_update) == 0;
    for (int k = 0; k < K; ++k) {
      kcpx* R = s->R + (size_t)k * M * M;
      kcpx* Rn = s->Rn + (size_t)k * M * M;
      if (need_ry) cov_update(R, s->X, M, K, k, a);
      if (need_rn) {
        if (oracle) {
          if (s->noise_pushed) cov_update(Rn, s->Xn, M, K, k, s->frame == 0 ? 0.f : s->alpha_n);
        } else {
          const float an = s->frame == 0 ? 0.f : s->alpha_n + (1.f - s->alpha_n) * s->p[k];
          cov_update(Rn, s->X, M, K, k, an);
        }
      }
      if (!upd) continue;
      if (c->method == BF_MPDR) {
        if (mvdr_from(s, k, R, trace_load(R, M, c->loading)) != 0) { das_weights(s, k); s->fallbacks++; }
      } else if (c->method == BF_MVDR) {
        if (mvdr_from(s, k, Rn, trace_load(Rn, M, c->loading)) != 0) { das_weights(s, k); s->fallbacks++; }
      } else if (c->method == BF_MVDR_RTF || c->method == BF_GEV) {
        const int gev = c->method == BF_GEV;
        const float ln = trace_load(Rn, M, c->loading);
        if (chol_factor(M, Rn, ln, s->Lc) != 0) { ref_weights(s, k); s->fallbacks++; continue; }
        kcpx* v = s->V + (size_t)k * M;
        double lambda = 0.0;   /* |Rn^-1 Ry v| for unit v -> principal generalized eigenvalue */
        for (int it = 0; it < c->rtf_iters; ++it) {   /* v <- normalise(Rn^-1 Ry v) */
          herm_matvec(M, R, v, s->b);
          chol_subst(M, s->Lc, s->b, s->z);
          double nn = 0.0;
          for (int m = 0; m < M; ++m) nn += (double)s->z[m].r * s->z[m].r + (double)s->z[m].i * s->z[m].i;
          if (!(nn > 1e-30)) break;
          lambda = sqrt(nn);
          const float g = (float)(1.0 / lambda);
          for (int m = 0; m < M; ++m) { v[m].r = s->z[m].r * g; v[m].i = s->z[m].i * g; }
        }
        /* lambda ~ 1 + whitened target SNR: below the gate the eigenvector is noise -> keep the previous RTF
           (weights are still recomputed below with the current R_n, so noise tracking continues) */
        kcpx* h = s->H + (size_t)k * M;
        if (lambda >= c->rtf_min_lambda) {
          herm_matvec(M, Rn, v, s->b);   /* h = (Rn + L I) v / (...)_ref: the SAME loaded matrix as in the solve */
          for (int m = 0; m < M; ++m) { s->b[m].r += ln * v[m].r; s->b[m].i += ln * v[m].i; }
          const kcpx hr = s->b[c->ref_mic];
          const double hh = (double)hr.r * hr.r + (double)hr.i * hr.i;
          if (hh > 1e-30)
            for (int m = 0; m < M; ++m) {
              const kcpx x = s->b[m];
              h[m].r = (float)((x.r * hr.r + x.i * hr.i) / hh);
              h[m].i = (float)((x.i * hr.r - x.r * hr.i) / hh);
            }
        }
        memcpy(s->A, h, (size_t)M * sizeof(kcpx));
        chol_subst(M, s->Lc, s->A, s->z);   /* z = Rn^-1 h */
        double den_r = 0.0, den_i = 0.0;    /* h^H z */
        for (int m = 0; m < M; ++m) {
          den_r += (double)s->A[m].r * s->z[m].r + (double)s->A[m].i * s->z[m].i;
          den_i += (double)s->A[m].r * s->z[m].i - (double)s->A[m].i * s->z[m].r;
        }
        const double dd = den_r * den_r + den_i * den_i;
        if (!(dd > 1e-30)) { ref_weights(s, k); s->fallbacks++; continue; }
        kcpx* wk = s->W + (size_t)k * M;
        if (gev) {   /* z = (Rn+L)^-1 h is the GEV eigenvector (gated); BAN: (Rn+L) z = h, h_ref = 1 -> phase 0,
                        g = sqrt(h^H h / M) / (z^H h): w = z g = w_rtf * sqrt(mean_m |h_m|^2) */
          double hh2 = 0.0;
          for (int m = 0; m < M; ++m) hh2 += (double)h[m].r * h[m].r + (double)h[m].i * h[m].i;
          if (!(den_r > 1e-30)) { ref_weights(s, k); s->fallbacks++; continue; }
          const double g = sqrt(hh2 / M) / den_r;   /* z^H h = conj(h^H z), real > 0 for PD (Rn+L) */
          for (int m = 0; m < M; ++m) { wk[m].r = (float)(s->z[m].r * g); wk[m].i = (float)(s->z[m].i * g); }
          continue;
        }
        for (int m = 0; m < M; ++m) {
          wk[m].r = (float)((s->z[m].r * den_r + s->z[m].i * den_i) / dd);
          wk[m].i = (float)((s->z[m].i * den_r - s->z[m].r * den_i) / dd);
        }
      } else {   /* Souden: w = (Rn+L)^-1 Phi_x e_ref / tr((Rn+L)^-1 Phi_x), Phi_x = R_y - R_n */
        if (chol_factor(M, Rn, trace_load(Rn, M, c->loading), s->Lc) != 0) { ref_weights(s, k); s->fallbacks++; continue; }
        double tr_r = 0.0, tr_i = 0.0;
        kcpx* wk = s->W + (size_t)k * M;
        for (int col = 0; col < M; ++col) {
          for (int i = 0; i < M; ++i) {   /* b = Phi_x[:, col] from the lower triangles (Hermitian) */
            const kcpx ry = i >= col ? R[i * M + col] : (kcpx){R[col * M + i].r, -R[col * M + i].i};
            const kcpx rn = i >= col ? Rn[i * M + col] : (kcpx){Rn[col * M + i].r, -Rn[col * M + i].i};
            s->b[i].r = ry.r - rn.r;
            s->b[i].i = ry.i - rn.i;
          }
          chol_subst(M, s->Lc, s->b, s->z);
          tr_r += s->z[col].r; tr_i += s->z[col].i;
          if (col == c->ref_mic) memcpy(s->A, s->z, (size_t)M * sizeof(kcpx));   /* keep (Rn^-1 Phi_x) e_ref */
        }
        const double dd = tr_r * tr_r + tr_i * tr_i;
        if (!(tr_r > 1e-12) || !(dd > 1e-30)) { ref_weights(s, k); s->fallbacks++; continue; }
        for (int m = 0; m < M; ++m) {   /* w = A / tr  (complex division) */
          wk[m].r = (float)((s->A[m].r * tr_r + s->A[m].i * tr_i) / dd);
          wk[m].i = (float)((s->A[m].i * tr_r - s->A[m].r * tr_i) / dd);
        }
      }
    }
  }
  s->noise_pushed = 0;
  /* WNG = |w^H d|^2 / (w^H w), averaged in dB over bins >= 200 Hz (for Souden: w.r.t. the free-field d) */
  double acc = 0.0;
  int nb = 0;
  for (int k = s->k_wng; k < K - 1; ++k) { acc += wng_db_bin(s, k); ++nb; }
  if (nb) { s->wng_acc += acc / nb; s->wng_n++; }
  bf_apply_weights(s, s->X, s->Y);
  s->frame++;
}

void bf_apply_weights(const bf_mvdr* s, const kcpx* X, kcpx* Y) {
  const int M = s->M, K = s->K;
  for (int k = 0; k < K; ++k) {
    float yr = 0.f, yi = 0.f;
    for (int m = 0; m < M; ++m) {   /* y = w^H x */
      const kcpx w = s->W[(size_t)k * M + m], x = X[(size_t)m * K + k];
      yr += w.r * x.r + w.i * x.i;
      yi += w.r * x.i - w.i * x.r;
    }
    Y[k].r = yr;
    Y[k].i = yi;
  }
}

float bf_mean_wng_db(const bf_mvdr* s) { return s->wng_n ? (float)(s->wng_acc / s->wng_n) : 0.f; }
float bf_mean_spp(const bf_mvdr* s) { return s->spp_n ? (float)(s->spp_acc / s->spp_n) : 0.f; }
long bf_fallbacks(const bf_mvdr* s) { return s->fallbacks; }
