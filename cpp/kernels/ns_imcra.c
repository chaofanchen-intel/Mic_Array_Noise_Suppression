#include "ns_imcra.h"

#include <math.h>
#include <string.h>

#include "kfft.h"
#include "kstft.h"

#define ALIGN16(x) (((x) + 15u) & ~(size_t)15u)
#define U_SUB 8
#define W_LOCAL 1
#define W_GLOBAL 15

/* IMCRA / OM-LSA constants that are not exposed (Cohen 2001/2003) */
static const float kBmin = 1.66f, kGamma0 = 4.6f, kGamma1 = 3.0f, kZeta0 = 1.67f;
static const float kBetaZ = 0.7f;                         /* recursive average of xi for q */
static const float kZetaMin = 0.1f, kZetaMax = 0.316228f; /* -10 dB, -5 dB */
static const float kZetaPmin = 1.0f, kZetaPmax = 10.0f;   /* 0 dB, 10 dB */
static const float kGammaMax = 1e8f;                       /* a-posteriori SNR cap, 80 dB (see step 1) */

struct ns_imcra {
  ns_imcra_cfg cfg;
  int H, K, V, k_lo;
  long frame;
  int sub_count, sw_init;
  float g_min, eta_min, zeta_frame_prev, zeta_peak;
  kstft* stft;
  kcpx* X;
  float *Ya2, *Sf, *S, *Smin, *Smin_sw, *St, *Smint, *Smint_sw, *lam_d, *lam_dav;
  float *eta2, *zeta, *gam, *eta, *v, *zloc, *Ind, *IY, *G, *SW, *SWt;   /* SW, SWt: [U_SUB][K] */
};

void ns_imcra_default_cfg(ns_imcra_cfg* c, int fs, int hop, int gain) {
  c->fs = fs; c->hop = hop; c->gain = gain;
  c->g_min_db = -18.f; c->eta_min_db = -18.f; c->alpha_eta = 0.92f; c->alpha_s = 0.9f; c->alpha_d = 0.85f;
  c->beta = 1.47f; c->min_win_s = 1.2f; c->q_max = 0.95f; c->f_lo_hz = 0.f;
}

static int cfg_ok(const ns_imcra_cfg* c) {
  return c && c->fs > 0 && c->hop > 0 && c->gain >= 0 && c->gain <= 2 && c->min_win_s > 0 && c->q_max > 0 &&
         c->q_max < 1;
}

size_t ns_imcra_mem_size(const ns_imcra_cfg* c) {
  if (!cfg_ok(c)) return 0;
  const size_t K = (size_t)c->hop + 1;
  return ALIGN16(sizeof(struct ns_imcra)) + ALIGN16(kstft_mem_size(c->hop)) + ALIGN16(K * sizeof(kcpx)) +
         19 * ALIGN16(K * sizeof(float)) + 2 * ALIGN16(U_SUB * K * sizeof(float));
}

ns_imcra* ns_imcra_init(void* mem, size_t size, const ns_imcra_cfg* c) {
  if (!cfg_ok(c) || !mem || size < ns_imcra_mem_size(c)) return NULL;
  unsigned char* p = (unsigned char*)mem;
  struct ns_imcra* s = (struct ns_imcra*)p;
  p += ALIGN16(sizeof(*s));
  s->cfg = *c;
  s->H = c->hop;
  s->K = c->hop + 1;
  const float hop_s = (float)c->hop / (float)c->fs;
  s->V = (int)lroundf(c->min_win_s / (U_SUB * hop_s));
  if (s->V < 1) s->V = 1;
  s->k_lo = (int)ceilf(c->f_lo_hz * 2.f * (float)c->hop / (float)c->fs);
  s->g_min = powf(10.f, c->g_min_db / 20.f);
  s->eta_min = powf(10.f, c->eta_min_db / 10.f);
  s->stft = kstft_init(c->hop, p, kstft_mem_size(c->hop));
  if (!s->stft) return NULL;
  p += ALIGN16(kstft_mem_size(c->hop));
  const size_t K = (size_t)s->K;
  s->X = (kcpx*)p; p += ALIGN16(K * sizeof(kcpx));
#define TAKE(ptr) ptr = (float*)p; p += ALIGN16(K * sizeof(float))
  TAKE(s->Ya2); TAKE(s->Sf); TAKE(s->S); TAKE(s->Smin); TAKE(s->Smin_sw); TAKE(s->St); TAKE(s->Smint);
  TAKE(s->Smint_sw); TAKE(s->lam_d); TAKE(s->lam_dav); TAKE(s->eta2); TAKE(s->zeta); TAKE(s->gam); TAKE(s->eta);
  TAKE(s->v); TAKE(s->zloc); TAKE(s->Ind); TAKE(s->IY); TAKE(s->G);
#undef TAKE
  s->SW = (float*)p; p += ALIGN16(U_SUB * K * sizeof(float));
  s->SWt = (float*)p;
  ns_imcra_reset(s);
  return s;
}

void ns_imcra_reset(ns_imcra* s) {
  kstft_reset(s->stft);
  s->frame = 0;
  s->sub_count = 0;
  s->sw_init = 0;
  s->zeta_frame_prev = 0.f;
  s->zeta_peak = kZetaPmin;
  for (int k = 0; k < s->K; ++k) s->G[k] = 1.f;
}

int ns_imcra_latency(const ns_imcra* s) { return s->H; }
const float* ns_imcra_noise_psd(const ns_imcra* s) { return s->lam_d; }
const float* ns_imcra_gain(const ns_imcra* s) { return s->G; }

/* Exponential integral E1(x), x > 0 (series below 1, continued fraction above; |rel err| < 1e-6) */
static float expint_e1(float xf) {
  const double x = xf < 1e-10f ? 1e-10 : (double)xf;
  if (x < 1.0) {
    double sum = 0.0, term = 1.0;
    for (int n = 1; n < 30; ++n) {
      term *= -x / n;
      sum += term / n;
      if (fabs(term / n) < 1e-9) break;
    }
    return (float)(-0.5772156649015329 - log(x) - sum);
  }
  if (x > 50.0) return 0.f;   /* E1(50) ~ 4e-24: expf(0.5 * E1) == 1.0f either way; also keeps inf out of the fraction */
  /* modified Lentz, continued fraction (Numerical Recipes 6.3) */
  double b = x + 1.0, c = 1e300, d = 1.0 / b, h = d;
  for (int i = 1; i < 100; ++i) {
    const double a = -(double)i * i;
    b += 2.0;
    d = 1.0 / (a * d + b);
    c = b + a / c;
    const double del = c * d;
    h *= del;
    if (fabs(del - 1.0) < 1e-9) break;
  }
  return (float)(h * exp(-x));
}

/* normalised Hann smoothing across frequency with half-width w (edge bins renormalised) */
static float hann_w(int j, int w);
static void freq_smooth(const float* in, float* out, int K, int w) {
  for (int k = 0; k < K; ++k) {
    float acc = 0.f, wsum = 0.f;
    for (int j = -w; j <= w; ++j) {
      const int kk = k + j;
      if (kk < 0 || kk >= K) continue;
      const float wt = hann_w(j, w);
      acc += wt * in[kk];
      wsum += wt;
    }
    out[k] = acc / wsum;
  }
}

static float p_of_zeta(float z, float zmin, float zmax) {
  if (z <= zmin) return 0.f;
  if (z >= zmax) return 1.f;
  return logf(z / zmin) / logf(zmax / zmin);
}

static float hann_w(int j, int w) {
  return 0.5f - 0.5f * cosf(2.f * 3.14159265f * (float)(j + w + 1) / (float)(2 * w + 2));
}

void ns_imcra_process(ns_imcra* s, float* x) {
  const int K = s->K;
  const ns_imcra_cfg* c = &s->cfg;
  kstft_analyze(s->stft, x, s->X);
  for (int k = 0; k < K; ++k) s->Ya2[k] = s->X[k].r * s->X[k].r + s->X[k].i * s->X[k].i + 1e-20f;
  freq_smooth(s->Ya2, s->Sf, K, W_LOCAL);

  if (s->frame == 0) {
    for (int k = 0; k < K; ++k) {
      s->lam_dav[k] = s->lam_d[k] = s->Ya2[k];
      s->S[k] = s->Smin[k] = s->Smin_sw[k] = s->St[k] = s->Smint[k] = s->Smint_sw[k] = s->Sf[k];
      s->eta2[k] = 1.f;   /* G_H1^2 * gamma of the previous frame */
      s->zeta[k] = 0.f;
    }
  }

  /* --- 1. a-posteriori SNR gamma, decision-directed a-priori SNR eta (previous noise estimate) */
  float zeta_mean = 0.f;
  for (int k = 0; k < K; ++k) {
    /* gamma is capped at 80 dB: after digital silence lam_d sits at its 1e-20 floor, gamma reaches ~1e24 and
       g * eta overflows float (inf -> NaN in expint_e1, then NaN in every later frame via eta2). The cap never binds
       above a real noise floor, and the gain is 1 there anyway. */
    float g = s->Ya2[k] / (s->lam_d[k] > 1e-20f ? s->lam_d[k] : 1e-20f);
    if (g > kGammaMax) g = kGammaMax;
    float eta = c->alpha_eta * s->eta2[k] + (1.f - c->alpha_eta) * (g > 1.f ? g - 1.f : 0.f);
    if (eta < s->eta_min) eta = s->eta_min;
    s->gam[k] = g;
    s->eta[k] = eta;
    s->v[k] = g * eta / (1.f + eta);
    s->zeta[k] = kBetaZ * s->zeta[k] + (1.f - kBetaZ) * eta;    /* recursive average used for q */
    zeta_mean += s->zeta[k];
  }
  zeta_mean /= (float)K;

  /* --- 2. OM-LSA frame-level speech presence (Cohen & Berdugo 2001, eqs. 22-24) */
  float P_frame = 1.f;
  if (c->gain == NS_GAIN_OMLSA) {
    if (zeta_mean > kZetaMin) {
      if (zeta_mean > s->zeta_frame_prev) {
        float zp = zeta_mean;
        if (zp < kZetaPmin) zp = kZetaPmin;
        if (zp > kZetaPmax) zp = kZetaPmax;
        s->zeta_peak = zp;
        P_frame = 1.f;
      } else {
        P_frame = p_of_zeta(zeta_mean, s->zeta_peak * kZetaMin, s->zeta_peak * kZetaMax);
      }
    } else {
      P_frame = 0.f;
    }
    s->zeta_frame_prev = zeta_mean;
    freq_smooth(s->zeta, s->zloc, K, W_LOCAL);
  }

  /* --- 3. spectral gain */
  for (int k = 0; k < K; ++k) {
    const float eta = s->eta[k], v = s->v[k];
    float GH1 = eta / (1.f + eta) * expf(0.5f * expint_e1(v));
    if (GH1 > 1.f) GH1 = 1.f;
    float G;
    if (c->gain == NS_GAIN_WIENER) {
      G = eta / (1.f + eta);
      if (G < s->g_min) G = s->g_min;
    } else if (c->gain == NS_GAIN_LSA) {
      G = GH1 < s->g_min ? s->g_min : GH1;
    } else {
      float acc = 0.f, wsum = 0.f;
      for (int j = -W_GLOBAL; j <= W_GLOBAL; ++j) {
        const int kk = k + j;
        if (kk < 0 || kk >= K) continue;
        const float wt = hann_w(j, W_GLOBAL);
        acc += wt * s->zeta[kk];
        wsum += wt;
      }
      const float P_local = p_of_zeta(s->zloc[k], kZetaMin, kZetaMax);
      const float P_global = p_of_zeta(acc / wsum, kZetaMin, kZetaMax);
      float q = 1.f - P_local * P_global * P_frame;
      if (q > c->q_max) q = c->q_max;
      const float pres = 1.f / (1.f + q / (1.f - q) * (1.f + eta) * expf(-v));
      G = powf(GH1, pres) * powf(s->g_min, 1.f - pres);
    }
    if (k < s->k_lo) G = s->g_min;
    s->eta2[k] = GH1 * GH1 * s->gam[k];
    s->G[k] = G;
    s->X[k].r *= G;
    s->X[k].i *= G;
  }
  kstft_synthesize(s->stft, s->X, x);

  /* --- 4. IMCRA noise update (Cohen 2003) */
  const float as = c->alpha_s;
  const int warm = s->frame < s->V;
  for (int k = 0; k < K; ++k) {
    s->S[k] = as * s->S[k] + (1.f - as) * s->Sf[k];
    if (warm) {
      s->Smin[k] = s->Smin_sw[k] = s->S[k];
    } else {
      if (s->S[k] < s->Smin[k]) s->Smin[k] = s->S[k];
      if (s->S[k] < s->Smin_sw[k]) s->Smin_sw[k] = s->S[k];
    }
  }
  /* first iteration: rough speech-absence indicator, both conditions (eq. 21) */
  for (int k = 0; k < K; ++k) {
    const float gmin = s->Ya2[k] / (kBmin * s->Smin[k]);
    const float zt = s->S[k] / (kBmin * s->Smin[k]);
    s->Ind[k] = (gmin < kGamma0 && zt < kZeta0) ? 1.f : 0.f;
    s->IY[k] = s->Ind[k] * s->Ya2[k];
  }
  /* second smoothing over speech-absent bins only (eqs. 26-27) */
  for (int k = 0; k < K; ++k) {
    float ai = 0.f, ay = 0.f;
    for (int j = -W_LOCAL; j <= W_LOCAL; ++j) {
      const int kk = k + j;
      if (kk < 0 || kk >= K) continue;
      const float wt = hann_w(j, W_LOCAL);
      ai += wt * s->Ind[kk];
      ay += wt * s->IY[kk];
    }
    const float sft = ai > 0.f ? ay / ai : s->St[k];
    s->St[k] = as * s->St[k] + (1.f - as) * sft;
    if (warm) {
      s->Smint[k] = s->Smint_sw[k] = s->St[k];
    } else {
      if (s->St[k] < s->Smint[k]) s->Smint[k] = s->St[k];
      if (s->St[k] < s->Smint_sw[k]) s->Smint_sw[k] = s->St[k];
    }
  }
  /* a-priori absence qhat (eq. 28), conditional presence phat (eq. 29), time-varying smoothing (eq. 10) */
  for (int k = 0; k < K; ++k) {
    const float gmin = s->Ya2[k] / (kBmin * s->Smint[k]);
    const float zt = s->S[k] / (kBmin * s->Smint[k]);
    float qhat;
    if (zt < kZeta0 && gmin <= 1.f) qhat = 1.f;
    else if (zt < kZeta0 && gmin < kGamma1) qhat = (kGamma1 - gmin) / (kGamma1 - 1.f);
    else qhat = 0.f;
    float phat;
    if (qhat >= 1.f) phat = 0.f;
    else if (qhat <= 0.f) phat = 1.f;
    else phat = 1.f / (1.f + qhat / (1.f - qhat) * (1.f + s->eta[k]) * expf(-s->v[k]));
    const float adt = c->alpha_d + (1.f - c->alpha_d) * phat;
    s->lam_dav[k] = adt * s->lam_dav[k] + (1.f - adt) * s->Ya2[k];
    s->lam_d[k] = c->beta * s->lam_dav[k];
  }

  /* sub-window bookkeeping: every V frames push the sub-window minima; minimum over U sub-windows */
  if (++s->sub_count >= s->V) {
    s->sub_count = 0;
    const size_t Kz = (size_t)K;
    if (!s->sw_init) {
      for (int u = 0; u < U_SUB; ++u) {
        memcpy(s->SW + u * Kz, s->Smin_sw, Kz * sizeof(float));
        memcpy(s->SWt + u * Kz, s->Smint_sw, Kz * sizeof(float));
      }
      s->sw_init = 1;
    } else {
      memmove(s->SW, s->SW + Kz, (U_SUB - 1) * Kz * sizeof(float));
      memmove(s->SWt, s->SWt + Kz, (U_SUB - 1) * Kz * sizeof(float));
      memcpy(s->SW + (U_SUB - 1) * Kz, s->Smin_sw, Kz * sizeof(float));
      memcpy(s->SWt + (U_SUB - 1) * Kz, s->Smint_sw, Kz * sizeof(float));
    }
    for (int k = 0; k < K; ++k) {
      float m1 = s->SW[k], m2 = s->SWt[k];
      for (int u = 1; u < U_SUB; ++u) {
        if (s->SW[u * Kz + k] < m1) m1 = s->SW[u * Kz + k];
        if (s->SWt[u * Kz + k] < m2) m2 = s->SWt[u * Kz + k];
      }
      s->Smin[k] = m1;
      s->Smint[k] = m2;
      s->Smin_sw[k] = s->S[k];
      s->Smint_sw[k] = s->St[k];
    }
  }
  s->frame++;
}
