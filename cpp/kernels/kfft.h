/* Portable real-FFT wrapper used by all kernels (KISS FFT underneath, caller-provided memory).
 * Keeping kernels on this tiny API lets a DSP build swap in a vendor FFT (e.g. HiFi NatureDSP)
 * or the host build swap in IPP/oneMKL, without touching algorithm code.
 * Conventions: forward is unnormalised; inverse is scaled by 1/n (so inv(fwd(x)) == x). n must be even. */
#ifndef MAPOC_KFFT_H
#define MAPOC_KFFT_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { float r, i; } kcpx;
typedef struct kfft kfft;

size_t kfft_mem_size(int n);
kfft*  kfft_init(int n, void* mem, size_t size);          /* NULL on failure */
void   kfft_forward(kfft* f, const float* in, kcpx* out);  /* n reals -> n/2+1 bins */
void   kfft_inverse(kfft* f, const kcpx* in, float* out);  /* n/2+1 bins -> n reals, scaled 1/n */
int    kfft_n(const kfft* f);

#ifdef __cplusplus
}
#endif
#endif
