/* Far-field DoA kernel: SRP-PHAT and GCC-PHAT (portable C, caller memory, POD config).
 *
 * Shared front end: per mic STFT (kstft, frame 2*hop); for every pair (i<j) the PHAT-weighted cross
 * spectrum X_i X_j^* / |X_i X_j^*| is recursively averaged (time constant avg_tau_s) inside [f_lo, f_hi].
 * Every `update` frames the averaged cross spectra are turned into generalized cross-correlations with
 * an inverse FFT of size interp * frame (zero-padded -> fractional-lag interpolation).
 *   DOA_SRP_PHAT : steered response power = sum over pairs of GCC at the TDOA of each grid direction
 *                  (DiBiase 2000; equivalent to pyroomacoustics SRP / ODAS SRP-PHAT up to the lag lookup).
 *   DOA_GCC_PHAT : per pair GCC peak -> TDOA estimate, direction = grid point minimising the squared TDOA
 *                  error summed over pairs (pairwise LS, Knapp & Carter 1976 weighting).
 * Grid: azimuth [0, 360) with az_step_deg, elevations el_min..el_max step el_step (el_step 0 -> el_min only).
 * Coordinate frame: python/mapoc/geometry.py (az CCW from +x, el above x-y plane).
 * A frame-energy gate (relative to a slow noise floor) skips the cross-spectrum update in silent frames.
 *
 * Tracking (track = 1): single-target outlier rejection on top of the per-update estimate.
 *   candidates : SRP: up to track_peaks local maxima of the SRP map with score >= track_peak_ratio * best;
 *                GCC: the LS direction only.
 *   continuity : the candidate closest to the track is accepted if within track_gate_deg; the track moves towards
 *                it (circular exponential smoothing, weight track_smooth).
 *   switching  : when the strongest peak is outside the gate, it must be the strongest for track_confirm consecutive
 *                updates (same place within the gate) before the track jumps there; it counts even while a weaker
 *                in-gate peak keeps the track alive, so a sidelobe near the old direction cannot block a switch.
 *                Isolated jumps are rejected as outliers. The first track is acquired the same way.
 *   evidence   : an update interval without any gated-active frame carries no new evidence -> the track is held.
 *   hold       : after track_hold updates without an accepted candidate the track is dropped (no output).
 * The output is the track (valid = 0 while there is none); conf = fraction of recent updates that confirmed it.
 *
 * Optional per-bin weights (mask-weighted SRP / GCC, NS hybrid): doa_gcc_set_weights(w) before a process() call
 * gives w_k in [0, 1] for that frame (e.g. a speech-presence mask from a neural NS on the ref mic, in this kernel's
 * STFT framing). Active frames then add v_k * PHAT_k to the pair averages (v = w^2 for mask_mode 1, the default; v = w
 * for mask_mode 2), and the GCC uses the averages without re-whitening, so each bin counts with its mean weight times
 * its phase coherence (mask-weighted GCC-PHAT, e.g. Grondin et al.). Without set_weights the kernel is unchanged
 * (bit-identical). */
#ifndef MAPOC_DOA_GCC_H
#define MAPOC_DOA_GCC_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { DOA_SRP_PHAT = 0, DOA_GCC_PHAT = 1 };
#define DOA_MAX_MICS 32
#define DOA_MAX_PEAKS 8

typedef struct {
  int   fs, hop, num_mics, method;
  float mic_xyz[DOA_MAX_MICS][3];
  float f_lo_hz, f_hi_hz;
  float avg_tau_s;       /* recursive averaging of the pair cross spectra */
  int   update_frames;   /* estimate every N frames */
  int   interp;          /* GCC lag interpolation factor (power of 2 preferred), e.g. 4 */
  float az_step_deg, el_min_deg, el_max_deg, el_step_deg;
  float gate_db;         /* frames this many dB above the noise floor update the statistics (0 = off) */
  float c_sound;
  /* tracking (see above); defaults: track 1, gate 25 deg, peak ratio 0.7, smooth 0.5, confirm 3, hold 30, peaks 4 */
  int   track;
  float track_gate_deg, track_peak_ratio, track_smooth;
  int   track_confirm, track_hold, track_peaks;
  int   mask_mode;       /* 1 | 2, only used once doa_gcc_set_weights() was called (default 1) */
} doa_gcc_cfg;

typedef struct { float az_deg, el_deg, conf; int valid; } doa_est;

typedef struct doa_gcc doa_gcc;

void   doa_gcc_default_cfg(doa_gcc_cfg* c, int fs, int hop, int num_mics, int method);
size_t doa_gcc_mem_size(const doa_gcc_cfg* c);
doa_gcc* doa_gcc_init(void* mem, size_t size, const doa_gcc_cfg* c);
void   doa_gcc_reset(doa_gcc* s);
/* mic[m] -> hop samples. Returns 1 when a new estimate was written to *out, else 0. */
int    doa_gcc_process(doa_gcc* s, const float* const* mic, doa_est* out);
/* w: hop + 1 weights for the next doa_gcc_process() call (copied); w = NULL leaves the weights as they are. */
void   doa_gcc_set_weights(doa_gcc* s, const float* w);

#ifdef __cplusplus
}
#endif
#endif
