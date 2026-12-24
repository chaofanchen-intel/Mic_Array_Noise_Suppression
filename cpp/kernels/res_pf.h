/* Classical residual-echo suppressor (RES post-filter) after a linear AEC (portable C, caller memory, POD config).
 *
 * Inputs per block and channel: e = linear AEC output (near end + noise + residual echo) and yhat = the linear
 * stage's echo estimate (for a linear-subtractive AEC: mic - e). Output: e with the residual echo suppressed.
 * STFT: kstft (frame 2 * hop, sqrt-Hann, 50 %) -> latency = hop samples.
 *
 * Residual echo PSD (Valin 2007, as in SpeexDSP mdf.c / preprocess.c):
 *   leak   eta = sum_k (Pe_k - <Pe_k>)(Py_k - <Py_k>) / sum_k (Py_k - <Py_k>)^2   (recursive averages, rate
 *          leak_tau_s; clamped to [leak_min, 1]); near end and noise are uncorrelated with yhat and drop out.
 *   lambda_k(t) = max(eta * Py_k(t), decay * lambda_k(t-1))    (decay per block: the echo tail beyond the filter)
 * Gain: Wiener with decision-directed a-priori signal-to-residual-echo ratio,
 *   gamma = Pe / (over * lambda),  xi = dd * G(t-1)^2 gamma(t-1) + (1 - dd) max(gamma - 1, 0),  G = xi / (1 + xi),
 *   G = max(G, gmin);  bins without echo (lambda ~ 0) pass with G = 1.
 * Defaults (a priori, SpeexDSP-like): leak_tau 0.5 s, decay 0.6 per 10 ms (scaled to the hop), over 2,
 * dd 0.9, gmin -30 dB (echo suppression floor), leak_min 0.005. */
#ifndef MAPOC_RES_PF_H
#define MAPOC_RES_PF_H
#include <stddef.h>

#include "kfft.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  int   fs, hop;
  float leak_tau_s, leak_min, decay_10ms, over, dd, gmin_db;
} res_pf_cfg;

typedef struct res_pf res_pf;

void   res_pf_default_cfg(res_pf_cfg* c, int fs, int hop);
size_t res_pf_mem_size(const res_pf_cfg* c);
res_pf* res_pf_init(void* mem, size_t size, const res_pf_cfg* c);
void   res_pf_reset(res_pf* s);
/* e, yhat: hop samples (one channel) -> out: hop samples, delayed by hop. out may alias e. */
void   res_pf_process(res_pf* s, const float* e, const float* yhat, float* out);
/* Same suppressor on spectra a host already has in kstft framing with this hop (e.g. the beamformer's own STFT,
 * so no second analysis / synthesis and no extra hop of latency): E (hop+1 bins) is replaced by the suppressed
 * spectrum; Y is the echo-estimate spectrum. Do not mix with res_pf_process() on the same instance. */
void   res_pf_process_spec(res_pf* s, kcpx* E, const kcpx* Y);
float  res_pf_leak(const res_pf* s);
float  res_pf_mean_gain_db(const res_pf* s);   /* mean log gain over bins and blocks since reset (diagnostic) */

#ifdef __cplusplus
}
#endif
#endif
