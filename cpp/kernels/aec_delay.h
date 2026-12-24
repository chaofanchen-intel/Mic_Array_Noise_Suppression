/* Streaming render -> capture bulk-delay estimator for the AEC front end (portable C, caller memory, POD config).
 *
 * Problem: on a real device the loudspeaker signal reaches the microphones D samples after the render reference is
 * handed to the AEC (driver / DSP buffers + acoustic path). A linear AEC only models delays inside its filter
 * (e.g. 100 ms), so the render must be delayed by about D first. Offline runs used one whole-file GCC-PHAT estimate
 * (python/mapoc/datasets/_common.py gcc_phat_delay); this kernel estimates D causally, block by block.
 *
 * Method (band-envelope correlation, robust to loudspeaker nonlinearity and gain):
 *   features  f_t[b] = log(eps + sum_{k in band b} |X_t(k)|^2) - mu[b]   (B log-spaced bands, kstft frame 2*hop;
 *             mu[b] = running mean, tau mean_tau_s), for the render r and the capture c (reference mic).
 *   per lag l = 0..L (L = max_delay_ms in blocks), updated only when the render block t-l was active:
 *             Sxy_l <- lam Sxy_l + sum_b c_t[b] r_{t-l}[b],   Sxx_l <- lam Sxx_l + sum_b c_t[b]^2,
 *             Syy_l <- lam Syy_l + sum_b r_{t-l}[b]^2,        rho_l = Sxy_l / sqrt(Sxx_l Syy_l)
 *             (lam = exp(-hop / (fs tau_s)) per update).
 *   decision  l* = argmax rho_l. A candidate becomes the output when rho_{l*} >= thr and l* has stayed the best
 *             (+-1 block) for hold_s; after the first lock it must also differ from the current lag by >= min_step
 *             blocks (hysteresis). The sample delay is (l* + delta) * hop, delta = parabolic peak offset in [-0.5, 0.5].
 * Resolution is about one block; the host subtracts a headroom (>= one block) so the true delay stays inside the
 * linear filter. Negative delays (capture ahead of render) cannot be compensated causally and read as lag 0.
 * Cost per block: two kstft analyses + (L+1) * B * 3 MACs (L = 50, B = 24 at 10 ms / 500 ms). */
#ifndef MAPOC_AEC_DELAY_H
#define MAPOC_AEC_DELAY_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  int   fs, hop;
  float max_delay_ms;   /* search range 0 .. max_delay_ms */
  int   bands;          /* number of log-spaced bands */
  float fmin_hz, fmax_hz;
  float tau_s;          /* correlation averaging time constant (counted over active updates) */
  float mean_tau_s;     /* feature mean removal */
  float thr;            /* minimum normalised correlation for a lock */
  float hold_s;         /* candidate must stay best this long */
  int   min_step;       /* relock only if the new lag differs by >= min_step blocks */
  float act_db;         /* render block RMS (dBFS, full scale 1.0) below which the block counts as silent */
} dly_est_cfg;

typedef struct dly_est dly_est;

void     dly_est_default_cfg(dly_est_cfg* c, int fs, int hop);
size_t   dly_est_mem_size(const dly_est_cfg* c);
dly_est* dly_est_init(void* mem, size_t size, const dly_est_cfg* c);
void     dly_est_reset(dly_est* s);
/* One block: render (hop samples, the raw, undelayed reference) and capture (hop samples, reference mic, before the
 * AEC). Returns 1 if the output delay changed in this block, else 0. */
int      dly_est_process(dly_est* s, const float* render, const float* capture);
int      dly_est_delay(const dly_est* s);      /* current estimate in samples (0 before the first lock) */
int      dly_est_locked(const dly_est* s);     /* 1 after the first lock */
float    dly_est_peak(const dly_est* s);       /* rho at the current best lag (diagnostic) */
int      dly_est_best_lag(const dly_est* s);   /* current argmax lag in blocks (diagnostic) */
int      dly_est_max_lag(const dly_est* s);    /* L */

#ifdef __cplusplus
}
#endif
#endif
