/* Single-channel streaming STFT for the portable kernels (architecture §13.3).
 * frame = 2 * hop, periodic sqrt-Hann analysis and synthesis window -> perfect reconstruction at 50 %
 * overlap. Each analyze() call consumes `hop` new samples and produces hop+1 bins; each synthesize() call
 * consumes hop+1 bins and emits `hop` output samples. Analysis followed by synthesis delays the signal by
 * exactly `hop` samples (report this as latency_samples). Caller-provided memory, no allocation after init.
 * Same framing as the Python prototypes (python/mapoc/proto/stft.py) up to the output shift. */
#ifndef MAPOC_KSTFT_H
#define MAPOC_KSTFT_H
#include <stddef.h>

#include "kfft.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kstft kstft;

size_t kstft_mem_size(int hop);
kstft* kstft_init(int hop, void* mem, size_t size); /* NULL on failure */
void   kstft_reset(kstft* s);
int    kstft_bins(const kstft* s);                  /* hop + 1 */
/* x: hop new samples -> X: hop+1 bins of the frame [last 2*hop samples] * window */
void   kstft_analyze(kstft* s, const float* x, kcpx* X);
/* X: hop+1 bins (modified spectrum) -> y: hop output samples (overlap-add) */
void   kstft_synthesize(kstft* s, const kcpx* X, float* y);

#ifdef __cplusplus
}
#endif
#endif
