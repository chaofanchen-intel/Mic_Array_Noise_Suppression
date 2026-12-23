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
  float* w;            /* [K] per-bin weights of the current frame (mask mode) */
  float* wbar;         /* [K] running mean of w over active frames */
  int masked;          /* set_weights was called at least once since init */
  int max_lag;         /* in interpolated samples */
  /* tracker */
  int n_active;                        /* gated-active frames since the last update */
  int has_track, miss, pend_n, hist;   /* hist: bit history of confirmations (conf) */
  float trk_az, trk_el, pend_az, pend_el;
  int n_cand;
  float cand_az[DOA_MAX_PEAKS], cand_el[DOA_MAX_PEAKS];
};

void doa_gcc_default_cfg(doa_gcc_cfg* c, int fs, int hop, int num_mics, int method) {
  memset(c, 0, sizeof(*c));
  c->fs = fs; c->hop = hop; c->num_mics = num_mics; c->method = method;
  c->f_lo_hz = 300.f; c->f_hi_hz = 4000.f; c->avg_tau_s = 0.25f; c->update_frames = 10; c->interp = 4;
  c->az_step_deg = 1.f; c->el_min_deg = 0.f; c->el_max_deg = 0.f; c->el_step_deg = 0.f; c->gate_db = 3.f;
  c->c_sound = 343.f;
  c->track = 1; c->track_gate_deg = 25.f; c->track_peak_ratio = 0.7f; c->track_smooth = 0.5f;
  c->track_confirm = 3; c->track_hold = 30; c->track_peaks = 4;
  c->mask_mode = 1;
}

static int n_el_of(const doa_gcc_cfg* c) {
  if (c->el_step_deg <= 0.f) return 1;
  return (int)floorf((c->el_max_deg - c->el_min_deg) / c->el_step_deg + 1e-3f) + 1;
}

static int cfg_ok(const doa_gcc_cfg* c) {
  return c && c->fs > 0 && c->hop > 0 && c->num_mics >= 2 && c->num_mics <= DOA_MAX_MICS && c->interp >= 1 &&
         c->az_step_deg > 0 && c->update_frames >= 1 && c->avg_tau_s > 0 && c->f_hi_hz > c->f_lo_hz &&
         (!c->track || (c->track_gate_deg > 0 && c->track_peak_ratio > 0 && c->track_peak_ratio <= 1 &&
                        c->track_smooth > 0 && c->track_smooth <= 1 && c->track_confirm >= 1 &&
                        c->track_hold >= 1 && c->track_peaks >= 1 && c->track_peaks <= DOA_MAX_PEAKS));
}

size_t doa_gcc_mem_size(const doa_gcc_cfg* c) {
  if (!cfg_ok(c)) return 0;
  const size_t M = c->num_mics, P = M * (M - 1) / 2, K = c->hop + 1, N = 2 * c->hop, L = c->interp * N;
  const size_t G = (size_t)lroundf(360.f / c->az_step_deg) * n_el_of(c);
  return ALIGN16(sizeof(struct doa_gcc)) + 2 * ALIGN16(P * sizeof(int)) + ALIGN16(M * sizeof(kstft*)) +
         M * ALIGN16(kstft_mem_size(c->hop)) + ALIGN16(kfft_mem_size((int)L)) + ALIGN16(M * K * sizeof(kcpx)) +
         ALIGN16(P * K * sizeof(kcpx)) + ALIGN16((L / 2 + 1) * sizeof(kcpx)) + ALIGN16(P * L * sizeof(float)) +
         ALIGN16(G * P * sizeof(float)) + ALIGN16(G * P * sizeof(int)) + 3 * ALIGN16(G * sizeof(float)) +
         ALIGN16(P * sizeof(float)) + 2 * ALIGN16(K * sizeof(float));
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
  s->tdoa_hat = (float*)p; p += ALIGN16(P * sizeof(float));
  s->w = (float*)p; p += ALIGN16(K * sizeof(float));
  s->wbar = (float*)p;
  s->masked = 0;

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
  memset(s->wbar, 0, (size_t)s->K * sizeof(float));
  for (int k = 0; k < s->K; ++k) s->w[k] = 1.f;
  s->frame = 0;
  s->primed = 0;
  s->floor_db = 1e9f;
  s->n_active = 0;
  s->has_track = s->miss = s->pend_n = s->hist = 0;
  s->trk_az = s->trk_el = s->pend_az = s->pend_el = 0.f;
  s->n_cand = 0;
}

static float wrap180(float d) {
  d = fmodf(d + 180.f, 360.f);
  return d < 0.f ? d + 180.f : d - 180.f;
}

/* angular distance in degrees: azimuth only on a 1-elevation grid, great circle otherwise */
static float ang_dist(const doa_gcc* s, float az1, float el1, float az2, float el2) {
  if (s->n_el == 1) return fabsf(wrap180(az1 - az2));
  const float d2r = PI_F / 180.f;
  float c = sinf(el1 * d2r) * sinf(el2 * d2r) + cosf(el1 * d2r) * cosf(el2 * d2r) * cosf((az1 - az2) * d2r);
  c = c > 1.f ? 1.f : (c < -1.f ? -1.f : c);
  return acosf(c) / d2r;
}

/* SRP candidates: local maxima (azimuth circular, elevation clamped) with score >= ratio * best, strongest first */
static void srp_candidates(doa_gcc* s, int best) {
  const float bv = s->score[best];
  s->n_cand = 1;
  s->cand_az[0] = s->grid_az[best]; s->cand_el[0] = s->grid_el[best];
  if (!(bv > 0.f)) return;
  float cs[DOA_MAX_PEAKS]; cs[0] = bv;
  for (int e = 0; e < s->n_el; ++e)
    for (int a = 0; a < s->n_az; ++a) {
      const int g = e * s->n_az + a;
      const float v = s->score[g];
      if (g == best || v < s->cfg.track_peak_ratio * bv) continue;
      int peak = 1;
      for (int de = -1; de <= 1 && peak; ++de)
        for (int da = -1; da <= 1; ++da) {
          if (!de && !da) continue;
          const int ee = e + de;
          if (ee < 0 || ee >= s->n_el) continue;
          const int aa = (a + da + s->n_az) % s->n_az;
          if (s->score[ee * s->n_az + aa] > v) { peak = 0; break; }
        }
      if (!peak) continue;
      int slot = s->n_cand;
      if (slot >= s->cfg.track_peaks) {              /* full: replace the weakest secondary peak if stronger */
        slot = 1;
        for (int i = 2; i < s->n_cand; ++i) if (cs[i] < cs[slot]) slot = i;
        if (s->n_cand < 2 || cs[slot] >= v) continue;
      } else {
        s->n_cand++;
      }
      cs[slot] = v; s->cand_az[slot] = s->grid_az[g]; s->cand_el[slot] = s->grid_el[g];
    }
  for (int i = 1; i < s->n_cand; ++i)               /* secondary peaks strongest first */
    for (int j = i + 1; j < s->n_cand; ++j)
      if (cs[j] > cs[i]) {
        float t = cs[i]; cs[i] = cs[j]; cs[j] = t;
        t = s->cand_az[i]; s->cand_az[i] = s->cand_az[j]; s->cand_az[j] = t;
        t = s->cand_el[i]; s->cand_el[i] = s->cand_el[j]; s->cand_el[j] = t;
      }
}

/* one tracker step on the current candidates; returns 1 if a track exists afterwards */
static int track_step(doa_gcc* s, int evidence) {
  const doa_gcc_cfg* c = &s->cfg;
  int accepted = 0;
  if (evidence && s->n_cand > 0) {
    const int best_in = s->has_track &&
                        ang_dist(s, s->cand_az[0], s->cand_el[0], s->trk_az, s->trk_el) <= c->track_gate_deg;
    if (!best_in) {
      /* the strongest peak is off the track (outlier or new direction): it counts towards a switch even while a
         weaker in-gate peak keeps the track alive below -- otherwise a sidelobe near the old direction would
         hold the track forever */
      const float az = s->cand_az[0], el = s->cand_el[0];
      if (s->pend_n > 0 && ang_dist(s, az, el, s->pend_az, s->pend_el) <= c->track_gate_deg) {
        s->pend_az = wrap180(s->pend_az + 0.5f * wrap180(az - s->pend_az));
        s->pend_el += 0.5f * (el - s->pend_el);
        s->pend_n++;
      } else {
        s->pend_az = az; s->pend_el = el; s->pend_n = 1;
      }
      if (s->pend_n >= c->track_confirm) {
        s->has_track = 1;
        s->trk_az = s->pend_az; s->trk_el = s->pend_el;
        s->pend_n = 0; s->miss = 0;
        accepted = 1;
      }
    }
    if (!accepted && s->has_track) {
      int bi = -1; float bd = 1e9f;
      for (int i = 0; i < s->n_cand; ++i) {
        const float d = ang_dist(s, s->cand_az[i], s->cand_el[i], s->trk_az, s->trk_el);
        if (d < bd) { bd = d; bi = i; }
      }
      if (bd <= c->track_gate_deg) {               /* continuity: follow the closest sufficiently strong peak */
        s->trk_az = wrap180(s->trk_az + c->track_smooth * wrap180(s->cand_az[bi] - s->trk_az));
        s->trk_el += c->track_smooth * (s->cand_el[bi] - s->trk_el);
        accepted = 1;
        s->miss = 0;
        if (best_in) s->pend_n = 0;                /* the strongest peak is back on the track */
      }
    }
  }
  if (s->has_track && !accepted && ++s->miss > c->track_hold) {
    s->has_track = 0;
    s->miss = 0;
  }
  s->hist = ((s->hist << 1) | accepted) & 0x3ff;    /* last 10 updates */
  return s->has_track;
}

static void gcc_of_pair(doa_gcc* s, int pq) {
  const int K = s->K, Lh = s->L / 2 + 1;
  memset(s->Cpad, 0, (size_t)Lh * sizeof(kcpx));
  const kcpx* c = s->C + (size_t)pq * K;
  if (s->masked) {   /* mask-weighted average: keep its magnitude (mean weight x coherence) as the bin weight */
    for (int k = s->k_lo; k <= s->k_hi; ++k) s->Cpad[k] = c[k];
  } else {
    for (int k = s->k_lo; k <= s->k_hi; ++k) {
      const float mag = sqrtf(c[k].r * c[k].r + c[k].i * c[k].i) + 1e-20f;   /* re-whiten the average */
      s->Cpad[k].r = c[k].r / mag;
      s->Cpad[k].i = c[k].i / mag;
    }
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
  if (active && s->masked) {   /* c = alpha c + (1 - alpha) v_k phat, v_k = w_k^2 (mode 1) or w_k (mode 2) */
    const float a = s->primed ? s->alpha : 0.f;
    for (int k = s->k_lo; k <= s->k_hi; ++k) {
      s->wbar[k] = s->cfg.mask_mode == 1 ? s->w[k] * s->w[k] : s->w[k];   /* this frame's bin weight */
    }
    for (int pq = 0; pq < s->P; ++pq) {
      const kcpx* xi = s->X + (size_t)s->pair_i[pq] * K;
      const kcpx* xj = s->X + (size_t)s->pair_j[pq] * K;
      kcpx* c = s->C + (size_t)pq * K;
      for (int k = s->k_lo; k <= s->k_hi; ++k) {
        float re = xi[k].r * xj[k].r + xi[k].i * xj[k].i;
        float im = xi[k].i * xj[k].r - xi[k].r * xj[k].i;
        const float mag = sqrtf(re * re + im * im) + 1e-20f;
        const float b = (1.f - a) * s->wbar[k];
        c[k].r = a * c[k].r + b * re / mag;
        c[k].i = a * c[k].i + b * im / mag;
      }
    }
    s->primed = 1;
    s->n_active++;
  } else if (active) {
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
    s->n_active++;
  }
  s->frame++;
  if (s->frame % s->cfg.update_frames) return 0;
  const int evidence = s->n_active > 0;
  s->n_active = 0;
  out->valid = s->primed;
  if (!s->primed) {
    out->az_deg = out->el_deg = out->conf = 0.f;
    if (s->cfg.track) { out->valid = 0; s->hist = (s->hist << 1) & 0x3ff; }
    return 1;
  }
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
  if (!s->cfg.track) {
    out->az_deg = s->grid_az[best];
    out->el_deg = s->grid_el[best];
    return 1;
  }
  if (s->cfg.method == DOA_SRP_PHAT) {
    srp_candidates(s, best);
  } else {
    s->n_cand = 1; s->cand_az[0] = s->grid_az[best]; s->cand_el[0] = s->grid_el[best];
  }
  out->valid = track_step(s, evidence);
  out->az_deg = s->trk_az;
  out->el_deg = s->trk_el;
  int ones = 0;
  for (int b = 0; b < 10; ++b) ones += (s->hist >> b) & 1;
  out->conf = (float)ones / 10.f;
  return 1;
}

void doa_gcc_set_weights(doa_gcc* s, const float* w) {
  if (!w) return;
  for (int k = 0; k < s->K; ++k) s->w[k] = w[k] < 0.f ? 0.f : (w[k] > 1.f ? 1.f : w[k]);
  s->masked = 1;
}
