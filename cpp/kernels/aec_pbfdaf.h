/* Two modes:
 *  vss = 0 : fixed step mu (SMOKE-ONLY twin of python/mapoc/proto/aec.py; diverges on speech + noise + far-end
 *            pauses, design review R-11 -> not a baseline).
 *  vss = 1 : the evaluated baseline. MDF-style variable step size (J.-M. Valin, "On adjusting the learning rate in
 *            frequency domain echo cancellation with double-talk", IEEE TASLP 2007), ported from the float path
 *            of SpeexDSP 1.2.1 libspeexdsp/mdf.c (BSD-3-Clause, external/speexdsp): leakage estimate (regression
 *            of residual vs echo-estimate spectra), residual-to-error ratio, per-bin step r/e, temporary rate
 *            before minimal adaptation. Differences to SpeexDSP: statistics are kept PER MICROPHONE (true M->M, no
 *            cross-mic coupling of the step control), uniform partition weighting (no proportional "prop"),
 *            no pre-emphasis / DC notch / two-path foreground filter, and the divergence guard resets only
 *            the affected microphone (counted in pbfdaf_resets()). */
/* PBFDAF linear AEC kernel (architecture v2 §13.3): portable C, caller-provided memory, no allocation
 * or I/O in process, no third-party dependency except kfft.h. M x R filters, M -> M in-place output.
 *
 * Capture and render are fed separately (WebRTC APM / SOF AEC style): push_render() queues one block of
 * R reference channels; process_capture() consumes one queued block. If no render block is queued the
 * kernel uses zeros, skips adaptation and returns PBFDAF_REF_UNDERRUN so the caller can flag the block.
 *
 * Python twin: python/mapoc/proto/aec.py (PbfdafAec). Same math, float32 here vs float64 there. */
#ifndef MAPOC_AEC_PBFDAF_H
#define MAPOC_AEC_PBFDAF_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {        /* POD so it can later become SOF configuration data */
  int   fs;
  int   block;          /* samples per block (= hop); FFT size = 2 * block */
  int   num_mics;       /* M */
  int   num_refs;       /* R >= 1 */
  float filter_ms;      /* echo-path length covered */
  float mu;             /* step size (0, 1] */
  float delta;          /* regulariser: delta * slow per-bin reference power (protects far-end pauses) */
  float avg_tau_ms;     /* time constant of the slow per-bin reference power */
  int   vss;            /* 0: fixed mu (smoke), 1: MDF-style variable step size (baseline) */
  int   two_path;       /* 1: foreground / background filters (see above); 0: the adaptive filter is the output */
  int   aumdf;          /* 0: MDF, every partition's gradient is constrained (2 FFTs per partition and mic per block);
                         * k >= 1: alternately constrained (AUMDF; k = 1 is SpeexDSP mdf.c): unconstrained gradients,
                         *    then the weights of partition 0 and of k rotating partitions are projected
                         *    (2 (k + 1) FFTs per mic per block; k >= P - 1 is the same filter as MDF) */
} pbfdaf_cfg;

enum { PBFDAF_OK = 0, PBFDAF_REF_UNDERRUN = 1, PBFDAF_REF_OVERFLOW = 2, PBFDAF_EINVAL = -1 };
#define PBFDAF_FIFO_BLOCKS 4

typedef struct pbfdaf pbfdaf;

size_t pbfdaf_mem_size(const pbfdaf_cfg* cfg);
int    pbfdaf_init(void* mem, size_t size, const pbfdaf_cfg* cfg, pbfdaf** st);
void   pbfdaf_reset(pbfdaf* st);
int    pbfdaf_partitions(const pbfdaf* st);
/* ref[r] points to `block` samples. Returns PBFDAF_REF_OVERFLOW (oldest block dropped) if the queue is full. */
int    pbfdaf_push_render(pbfdaf* st, const float* const* ref);
/* mic[m] points to `block` samples, replaced by the echo-cancelled error signal.
 * dt_hint: -1 unknown (adapt), 0 no double talk (adapt), 1 double talk (freeze adaptation). */
int    pbfdaf_process_capture(pbfdaf* st, float* const* mic, int dt_hint);
/* vss diagnostics: number of per-mic divergence resets so far; leakage estimate of mic m */
long   pbfdaf_resets(const pbfdaf* st);
/* two-path diagnostics: background -> foreground copies, foreground -> background back-tracks (all mics) */
long   pbfdaf_fg_updates(const pbfdaf* st);
long   pbfdaf_bg_resets(const pbfdaf* st);
float  pbfdaf_leak(const pbfdaf* st, int m);

#ifdef __cplusplus
}
#endif
#endif
