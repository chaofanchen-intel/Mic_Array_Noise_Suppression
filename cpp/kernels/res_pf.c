#include "res_pf.h"

#include <math.h>
#include <string.h>

#include "kstft.h"

#define ALIGN16(x) (((x) + 15u) & ~(size_t)15u)

struct res_pf {
  res_pf_cfg cfg;
  int K;
  float a_leak, decay, gmin, eta;
  kstft* se;   /* analysis + synthesis of e */
  kstft* sy;   /* analysis of yhat */
  kcpx* E; kcpx* Y;
  float* Peh; float* Pyh;   /* [K] recursive means of the power spectra (for the leak covariance) */
  float* lam;               /* [K] residual-echo PSD */
  float* g2post;            /* [K] G(t-1)^2 * gamma(t-1) */
  double cov, var, gsum;
  long gcount;
};

void res_pf_default_cfg(res_pf_cfg* c, int fs, int hop) {
  memset(c, 0, sizeof(*c));
  c->fs = fs; c->hop = hop;
  c->leak_tau_s = 0.5f; c->leak_min = 0.005f; c->decay_10ms = 0.6f; c->over = 2.f; c->dd = 0.9f; c->gmin_db = -30.f;
}

static int cfg_ok(const res_pf_cfg* c) {
  return c && c->fs > 0 && c->hop > 0 && c->leak_tau_s > 0 && c->leak_min >= 0 && c->leak_min <= 1 &&
         c->decay_10ms >= 0 && c->decay_10ms < 1 && c->over > 0 && c->dd >= 0 && c->dd < 1 && c->gmin_db <= 0;
}

size_t res_pf_mem_size(const res_pf_cfg* c) {
  if (!cfg_ok(c)) return 0;
  const size_t K = (size_t)c->hop + 1;
  return ALIGN16(sizeof(struct res_pf)) + 2 * ALIGN16(kstft_mem_size(c->hop)) + 2 * ALIGN16(K * sizeof(kcpx)) +
         4 * ALIGN16(K * sizeof(float));
}

res_pf* res_pf_init(void* mem, size_t size, const res_pf_cfg* c) {
  if (!cfg_ok(c) || !mem || size < res_pf_mem_size(c)) return NULL;
  unsigned char* p = (unsigned char*)mem;
  struct res_pf* s = (struct res_pf*)p;
  p += ALIGN16(sizeof(*s));
  s->cfg = *c;
  s->K = c->hop + 1;
  const size_t K = (size_t)s->K, ks = kstft_mem_size(c->hop);
  s->se = kstft_init(c->hop, p, ks); p += ALIGN16(ks);
  s->sy = kstft_init(c->hop, p, ks); p += ALIGN16(ks);
  if (!s->se || !s->sy) return NULL;
  s->E = (kcpx*)p; p += ALIGN16(K * sizeof(kcpx));
  s->Y = (kcpx*)p; p += ALIGN16(K * sizeof(kcpx));
  s->Peh = (float*)p; p += ALIGN16(K * sizeof(float));
  s->Pyh = (float*)p; p += ALIGN16(K * sizeof(float));
  s->lam = (float*)p; p += ALIGN16(K * sizeof(float));
  s->g2post = (float*)p;
  const float bs = (float)c->hop / (float)c->fs;   /* block length in s */
  s->a_leak = expf(-bs / c->leak_tau_s);
  s->decay = powf(c->decay_10ms, bs / 0.01f);
  s->gmin = powf(10.f, c->gmin_db / 20.f);
  res_pf_reset(s);
  return s;
}

void res_pf_reset(res_pf* s) {
  kstft_reset(s->se);
  kstft_reset(s->sy);
  const size_t K = (size_t)s->K;
  memset(s->Peh, 0, K * sizeof(float));
  memset(s->Pyh, 0, K * sizeof(float));
  memset(s->lam, 0, K * sizeof(float));
  memset(s->g2post, 0, K * sizeof(float));
  s->cov = 0; s->var = 0; s->eta = 1.f; s->gsum = 0; s->gcount = 0;
}

void res_pf_process(res_pf* s, const float* e, const float* yhat, float* out) {
  kstft_analyze(s->se, e, s->E);
  kstft_analyze(s->sy, yhat, s->Y);
  res_pf_process_spec(s, s->E, s->Y);
  kstft_synthesize(s->se, s->E, out);
}

void res_pf_process_spec(res_pf* s, kcpx* E, const kcpx* Y) {
  const int K = s->K;
  const res_pf_cfg* c = &s->cfg;
  /* leak: covariance of the power spectra around their running means (Valin 2007) */
  double cov = 0, var = 0;
  for (int k = 0; k < K; ++k) {
    const float pe = E[k].r * E[k].r + E[k].i * E[k].i;
    const float py = Y[k].r * Y[k].r + Y[k].i * Y[k].i;
    s->Peh[k] = 0.95f * s->Peh[k] + 0.05f * pe;
    s->Pyh[k] = 0.95f * s->Pyh[k] + 0.05f * py;
    const double de = pe - s->Peh[k], dy = py - s->Pyh[k];
    cov += de * dy;
    var += dy * dy;
  }
  s->cov = s->a_leak * s->cov + (1.0 - s->a_leak) * cov;
  s->var = s->a_leak * s->var + (1.0 - s->a_leak) * var;
  float eta = s->var > 1e-30 ? (float)(s->cov / s->var) : 1.f;
  if (eta > 1.f) eta = 1.f;
  if (eta < c->leak_min) eta = c->leak_min;
  s->eta = eta;
  double glog = 0;
  for (int k = 0; k < K; ++k) {
    const float pe = E[k].r * E[k].r + E[k].i * E[k].i;
    const float py = Y[k].r * Y[k].r + Y[k].i * Y[k].i;
    const float r = eta * py, dl = s->decay * s->lam[k];
    s->lam[k] = r > dl ? r : dl;
    const float lam = c->over * s->lam[k] + 1e-20f;
    const float gamma = pe / lam;
    const float gm1 = gamma - 1.f;
    const float xi = c->dd * s->g2post[k] + (1.f - c->dd) * (gm1 > 0.f ? gm1 : 0.f);
    float g = xi / (1.f + xi);
    if (s->lam[k] <= 1e-18f) g = 1.f;   /* no echo energy in this bin */
    if (g < s->gmin) g = s->gmin;
    s->g2post[k] = g * g * gamma;
    E[k].r *= g;
    E[k].i *= g;
    glog += 20.0 * log10((double)g);
  }
  s->gsum += glog / K;
  s->gcount++;
}

float res_pf_leak(const res_pf* s) { return s->eta; }
float res_pf_mean_gain_db(const res_pf* s) { return s->gcount ? (float)(s->gsum / (double)s->gcount) : 0.f; }
