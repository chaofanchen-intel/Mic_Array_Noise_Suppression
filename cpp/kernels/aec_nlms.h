/* Time-domain NLMS linear AEC kernel (design aec_nlms, P0: short-tail wiring diagnostic, NOT the long-tail
 * baseline -- that is PBFDAF). Portable C, caller-provided memory, no allocation or I/O in process.
 *
 * Per mic m and reference r an L-tap FIR w_mr; per sample
 *     e_m(n) = d_m(n) - sum_r w_mr^T x_r(n),
 *     w_mr  += mu * e_m(n) * x_r(n) / (sum_r ||x_r(n)||^2 + delta * L * P_x),
 * (Nagumo & Noda 1967; Haykin, Adaptive Filter Theory, ch. 6) with x_r(n) the last L reference samples and P_x a
 * slow (1 s) average of the reference power per sample (regulariser for far-end pauses). M -> M in place.
 *
 * Optional Geigel double-talk detector (Duttweiler, IEEE Trans. Commun. 1978), per block and mic:
 * max|d| > geigel_t * max|x| over the last L + block samples -> no adaptation for hangover_ms.
 * geigel_t <= 0 disables it. External double-talk flag (1) also freezes adaptation.
 * Divergence guard: residual energy above 4x the mic energy (both smoothed over ~0.25 s) resets that mic's
 * filters (counted). Latency 0. Compute O(M R L) MAC per sample (x2 for the update). */
#ifndef MAPOC_AEC_NLMS_H
#define MAPOC_AEC_NLMS_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  int   fs, block, num_mics, num_refs;
  float filter_ms;    /* L = filter_ms * fs / 1000 taps */
  float mu;           /* (0, 2) */
  float delta;        /* relative regulariser, x L * P_x */
  float geigel_t;     /* Geigel threshold (amplitude ratio); <= 0: off */
  float hangover_ms;  /* adaptation hold after a Geigel detection */
} nlms_cfg;

typedef struct aec_nlms aec_nlms;

void      nlms_default_cfg(nlms_cfg* c, int fs, int block, int num_mics, int num_refs);
size_t    nlms_mem_size(const nlms_cfg* c);                       /* 0 on invalid config */
aec_nlms* nlms_init(void* mem, size_t size, const nlms_cfg* c);   /* NULL on failure */
void      nlms_reset(aec_nlms* s);
/* ref[r] -> block samples, queued (up to 16 blocks) */
void      nlms_push_render(aec_nlms* s, const float* const* ref);
/* mic[m] -> block samples, replaced by the residual in place. Returns 1 on render underrun (no adaptation). */
int       nlms_process_capture(aec_nlms* s, float* const* mic, int double_talk);
int       nlms_taps(const aec_nlms* s);
long      nlms_resets(const aec_nlms* s);
float     nlms_hold_fraction(const aec_nlms* s);                  /* fraction of mic-blocks with adaptation held */

#ifdef __cplusplus
}
#endif
#endif
