/* Narrowband STFT beamformer kernel, M -> 1 (portable C, caller memory, POD config).
 *
 * Methods (all distortionless w.r.t. the reference mic: w^H d = 1 with d_ref = 1, or Souden's ref-mic form):
 *   BF_DAS         : delay-and-sum, w = d / M.
 *   BF_SD          : superdirective = MVDR against a spherically isotropic (diffuse) noise field,
 *                    Gamma_ij(f) = sinc(2 pi f |r_i - r_j| / c), w = (Gamma + mu I)^-1 d / (d^H (Gamma + mu I)^-1 d).
 *                    mu starts at sd_mu and is doubled per bin until WNG >= wng_min_db (Cox-style WNG
 *                    constraint by diagonal loading). Data independent: weights change only with steering.
 *   BF_MPDR        : MVDR with the MIXTURE covariance R_y (no noise estimate),
 *                    w = (R_y + L I)^-1 d / (d^H (R_y + L I)^-1 d). Prone to target cancellation under steering
 *                    mismatch (reverberation, DoA error); kept as the "no noise statistics" reference.
 *   BF_MVDR        : MVDR with a NOISE covariance R_n, w = (R_n + L I)^-1 d / (d^H (R_n + L I)^-1 d).
 *   BF_MVDR_SOUDEN : steering-free MVDR (Souden, Benesty, Affes, IEEE TASLP 2010; pb_bss get_mvdr_vector_souden):
 *                    Phi_x = R_y - R_n, w = (R_n + L I)^-1 Phi_x e_ref / tr((R_n + L I)^-1 Phi_x).
 *                    Uses the reverberant relative transfer function implied by the covariances instead of a
 *                    free-field d, so it targets the ref-mic speech image (incl. its reverberation).
 *                    Sensitive to noise residue in Phi_x = R_y - R_n (finite averaging); kept for comparison.
 *   BF_MVDR_RTF    : steering-free MVDR with the relative transfer function from covariance whitening / GEVD
 *                    (Markovich-Golan & Gannot, ICASSP 2015): v = principal eigenvector of R_n^-1 R_y (power
 *                    iteration warm-started from the previous frame, rtf_iters per update), h = R_n v / (R_n v)_ref,
 *                    w = R_n^-1 h / (h^H R_n^-1 h). Rank-1 projection -> robust to the residue that hurts Souden.
 *                    Bins whose eigenvalue is below rtf_min_lambda (no target) keep their previous weights
 *                    (ref-mic passthrough until the first update).
 *   BF_GEV         : max-SNR / generalized-eigenvector beamformer with blind analytic normalisation (Warsitz &
 *                    Haeb-Umbach, IEEE TASLP 2007; Heymann et al., ICASSP 2016; pb_bss get_gev_vector +
 *                    blind_analytic_normalization). Shares the BF_MVDR_RTF path: the principal generalized eigenvector
 *                    of (R_y, R_n) is z = (R_n + L I)^-1 h (h = gated RTF, h_ref = 1), so (R_n + L I) z = h and BAN gives
 *                    w = z sqrt(h^H h / M) / (z^H h) = w_MVDR_RTF * sqrt(mean_m |h_m|^2), with zero target phase at the
 *                    ref mic (fixes the eigenvector phase ambiguity). Same output SNR per bin as BF_MVDR_RTF; differs
 *                    only in the per-bin target gain (average-mic instead of ref-mic response: not distortionless).
 * L = loading * tr(R)/M (relative diagonal loading). Weights recomputed every `w_update` frames.
 *
 * Noise covariance R_n (BF_MVDR, BF_MVDR_SOUDEN, BF_MVDR_RTF), noise_mode:
 *   BF_NOISE_SPP    : MCRA-style speech presence (Cohen & Berdugo, IEEE SPL 2002) on the mic-averaged power:
 *                     S = a_s S + (1-a_s) P, minimum tracked over windows of min_win_s, I = [S > delta Smin],
 *                     p = a_p p + (1-a_p) I, R_n <- a~ R_n + (1-a~) x x^H with a~ = a_n + (1-a_n) p.
 *                     The first init_s seconds are assumed noise-only (p = 0).
 *   BF_NOISE_ORACLE : R_n from the true noise component, fed per block with bf_push_noise() BEFORE bf_process()
 *                     (oracle upper bound; never a deployable number).
 *   BF_NOISE_MASK   : same R_n recursion as SPP, but the speech presence p[k] of the next frame comes from outside
 *                     (bf_push_mask() BEFORE bf_process(); e.g. a neural single-channel NS on the ref mic: mask-MVDR).
 * R_y (BF_MPDR, BF_MVDR_SOUDEN, BF_MVDR_RTF): R_y <- a R_y + (1-a) x x^H, time constant cov_tau_s.
 *
 * Steering: far field, az/el in the project frame (python/mapoc/geometry.py), bf_set_steer().
 * Diagnostics: mean white-noise gain |w^H d|^2 / w^H w (dB) over bins >= 200 Hz, averaged over frames.
 * Weights of the last frame are exposed for shadow filtering (report §6.1.2). Latency: hop (kstft).
 * References: pyroomacoustics beamforming (das / rake_mvdr), pb_bss.extraction.beamformer (get_mvdr_vector,
 * get_mvdr_vector_souden), both MIT; no code copied. */
#ifndef MAPOC_BF_MVDR_H
#define MAPOC_BF_MVDR_H
#include <stddef.h>

#include "kfft.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { BF_DAS = 0, BF_MPDR = 1, BF_SD = 2, BF_MVDR = 3, BF_MVDR_SOUDEN = 4, BF_MVDR_RTF = 5, BF_GEV = 6 };
enum { BF_NOISE_SPP = 0, BF_NOISE_ORACLE = 1, BF_NOISE_MASK = 2 };
#define BF_MAX_MICS 32

typedef struct {
  int   fs, hop, num_mics, method, ref_mic;
  float mic_xyz[BF_MAX_MICS][3];
  float cov_tau_s;    /* mixture covariance time constant (MPDR, Souden) */
  float loading;      /* diagonal loading relative to tr(R)/M (MPDR, MVDR, Souden) */
  int   w_update;     /* recompute data-dependent weights every N frames */
  float c_sound;
  /* superdirective */
  float sd_mu;        /* initial absolute loading of the diffuse coherence matrix */
  float wng_min_db;   /* WNG floor for BF_SD */
  /* noise covariance (MVDR, Souden) */
  int   noise_mode;   /* BF_NOISE_SPP | BF_NOISE_ORACLE | BF_NOISE_MASK */
  float noise_tau_s;  /* R_n time constant when noise is present */
  float spp_delta;    /* MCRA threshold on S / Smin */
  float min_win_s;    /* MCRA minimum-tracking window */
  float init_s;       /* initial noise-only period */
  int   rtf_iters;    /* power iterations per weight update (BF_MVDR_RTF) */
  float rtf_min_lambda; /* update the RTF only if the principal generalized eigenvalue exceeds this (1 + SNR) */
} bf_cfg;

typedef struct bf_mvdr bf_mvdr;

void   bf_default_cfg(bf_cfg* c, int fs, int hop, int num_mics, int method);
size_t bf_mem_size(const bf_cfg* c);
bf_mvdr* bf_init(void* mem, size_t size, const bf_cfg* c);
void   bf_reset(bf_mvdr* s);
void   bf_set_steer(bf_mvdr* s, float az_deg, float el_deg);   /* cheap if unchanged */
/* BF_NOISE_ORACLE only: noise[m] -> hop samples of the true noise component of the next bf_process() block */
void   bf_push_noise(bf_mvdr* s, const float* const* noise);
/* BF_NOISE_MASK only: presence[hop+1] in [0, 1] (clipped) for the next bf_process() frame */
void   bf_push_mask(bf_mvdr* s, const float* presence);
/* mic[m] -> hop samples; out -> hop samples (delayed by hop) */
void   bf_process(bf_mvdr* s, const float* const* mic, float* out);
/* bf_process() split for hosts that keep working in this STFT domain (one synthesis instead of a second STFT):
 * bf_analyze() = bf_process() without the synthesis; afterwards bf_beam_spectrum() is the frame's beam spectrum and
 * bf_mic_spectrum(m) the analysed spectrum of mic m (hop+1 bins each, valid until the next call). bf_synthesize()
 * runs the beamformer's synthesis on any (e.g. post-filtered) spectrum; call it once per bf_analyze(). */
void   bf_analyze(bf_mvdr* s, const float* const* mic);
const kcpx* bf_beam_spectrum(const bf_mvdr* s);
const kcpx* bf_mic_spectrum(const bf_mvdr* s, int m);
void   bf_synthesize(bf_mvdr* s, const kcpx* Y, float* out);
/* apply the weights of the last bf_process() frame to the spectra X[m][hop+1] -> Y[hop+1] */
void   bf_apply_weights(const bf_mvdr* s, const kcpx* X, kcpx* Y);
float  bf_mean_wng_db(const bf_mvdr* s);    /* averaged over frames and bins in [200 Hz, fs/2) */
float  bf_mean_spp(const bf_mvdr* s);       /* mean speech presence (SPP mode), diagnostics */
long   bf_fallbacks(const bf_mvdr* s);      /* bins where a solve failed and a fallback weight was used */
int    bf_bins(const bf_mvdr* s);

#ifdef __cplusplus
}
#endif
#endif
