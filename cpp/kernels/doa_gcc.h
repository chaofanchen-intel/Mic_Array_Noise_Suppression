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
 * A frame-energy gate (relative to a slow noise floor) skips the cross-spectrum update in silent frames. */
#ifndef MAPOC_DOA_GCC_H
#define MAPOC_DOA_GCC_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { DOA_SRP_PHAT = 0, DOA_GCC_PHAT = 1 };
#define DOA_MAX_MICS 32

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
} doa_gcc_cfg;

typedef struct { float az_deg, el_deg, conf; int valid; } doa_est;

typedef struct doa_gcc doa_gcc;

void   doa_gcc_default_cfg(doa_gcc_cfg* c, int fs, int hop, int num_mics, int method);
size_t doa_gcc_mem_size(const doa_gcc_cfg* c);
doa_gcc* doa_gcc_init(void* mem, size_t size, const doa_gcc_cfg* c);
void   doa_gcc_reset(doa_gcc* s);
/* mic[m] -> hop samples. Returns 1 when a new estimate was written to *out, else 0. */
int    doa_gcc_process(doa_gcc* s, const float* const* mic, doa_est* out);

#ifdef __cplusplus
}
#endif
#endif
