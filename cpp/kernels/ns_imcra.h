/* Single-channel STFT-domain noise suppression kernel (architecture §13.3: portable C, caller memory,
 * POD config, no allocation or I/O in process).
 *
 * Noise PSD: IMCRA (I. Cohen, "Noise spectrum estimation in adverse environments: improved minima
 *   controlled recursive averaging", IEEE TSAP 11(5), 2003) -- two-iteration minimum tracking with
 *   U sub-windows of V frames, speech-presence-controlled recursive averaging, bias compensation beta.
 * Gain (selectable, all share the same IMCRA noise estimate and decision-directed a-priori SNR):
 *   NS_GAIN_OMLSA : OM-LSA (I. Cohen, B. Berdugo, "Speech enhancement for non-stationary noise
 *                   environments", Signal Processing 81, 2001): G = G_LSA^p * G_min^(1-p), with the a-priori
 *                   speech-absence probability q from local / global / frame recursive SNR averages.
 *   NS_GAIN_LSA   : Ephraim-Malah log-spectral amplitude estimator, floored at G_min.
 *   NS_GAIN_WIENER: Wiener gain xi / (1 + xi), floored at G_min.
 * Default constants follow Cohen's published values (alpha_s 0.9, alpha_d 0.85, alpha_eta 0.92, beta 1.47,
 * B_min 1.66, gamma0 4.6, gamma1 3, zeta0 1.67, U 8). Reference port consulted for structure only:
 * external/omlsa-imcra (no license -> not copied). Framing: kstft.h (frame 2*hop, latency = hop). */
#ifndef MAPOC_NS_IMCRA_H
#define MAPOC_NS_IMCRA_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { NS_GAIN_OMLSA = 0, NS_GAIN_LSA = 1, NS_GAIN_WIENER = 2 };

typedef struct {
  int   fs;
  int   hop;            /* samples; frame = 2 * hop */
  int   gain;           /* NS_GAIN_* */
  float g_min_db;       /* gain floor (OM-LSA: gain under speech absence), e.g. -18 */
  float eta_min_db;     /* a-priori SNR floor, e.g. -18 */
  float alpha_eta;      /* decision-directed weight, 0.92 */
  float alpha_s;        /* IMCRA time smoothing, 0.9 */
  float alpha_d;        /* IMCRA noise smoothing, 0.85 */
  float beta;           /* IMCRA bias compensation, 1.47 */
  float min_win_s;      /* minimum-search window U*V frames (s), ~1.0-1.5 */
  float q_max;          /* OM-LSA max a-priori absence probability, 0.95 */
  float f_lo_hz;        /* bins below get G_min (0 = none) */
} ns_imcra_cfg;

typedef struct ns_imcra ns_imcra;

void   ns_imcra_default_cfg(ns_imcra_cfg* c, int fs, int hop, int gain);
size_t ns_imcra_mem_size(const ns_imcra_cfg* c);
ns_imcra* ns_imcra_init(void* mem, size_t size, const ns_imcra_cfg* c);  /* NULL on failure */
void   ns_imcra_reset(ns_imcra* s);
int    ns_imcra_latency(const ns_imcra* s);                               /* = hop */
/* in-place: x holds `hop` samples, replaced by the enhanced output delayed by hop samples */
void   ns_imcra_process(ns_imcra* s, float* x);
/* last frame diagnostics (optional) */
const float* ns_imcra_noise_psd(const ns_imcra* s);   /* [hop+1] lambda_d */
const float* ns_imcra_gain(const ns_imcra* s);        /* [hop+1] */

#ifdef __cplusplus
}
#endif
#endif
