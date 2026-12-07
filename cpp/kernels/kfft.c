#include "kfft.h"

#include <string.h>

#include "kiss_fftr.h"

#define ALIGN16(x) (((x) + 15u) & ~(size_t)15u)

struct kfft {
  int n;
  kiss_fftr_cfg fwd, inv;
};

static size_t cfg_size(int n, int inverse) {
  size_t len = 0;
  kiss_fftr_alloc(n, inverse, NULL, &len);
  return len;
}

size_t kfft_mem_size(int n) {
  return ALIGN16(sizeof(struct kfft)) + ALIGN16(cfg_size(n, 0)) + ALIGN16(cfg_size(n, 1));
}

kfft* kfft_init(int n, void* mem, size_t size) {
  if (n <= 0 || (n & 1) || !mem || size < kfft_mem_size(n)) return NULL;
  unsigned char* p = (unsigned char*)mem;
  struct kfft* f = (struct kfft*)p;
  p += ALIGN16(sizeof(struct kfft));
  size_t lf = cfg_size(n, 0), li = cfg_size(n, 1);
  f->n = n;
  f->fwd = kiss_fftr_alloc(n, 0, p, &lf);
  p += ALIGN16(cfg_size(n, 0));
  f->inv = kiss_fftr_alloc(n, 1, p, &li);
  return (f->fwd && f->inv) ? f : NULL;
}

void kfft_forward(kfft* f, const float* in, kcpx* out) {
  kiss_fftr(f->fwd, in, (kiss_fft_cpx*)out);
}

void kfft_inverse(kfft* f, const kcpx* in, float* out) {
  kiss_fftri(f->inv, (const kiss_fft_cpx*)in, out);
  const float s = 1.0f / (float)f->n;
  for (int i = 0; i < f->n; ++i) out[i] *= s;
}

int kfft_n(const kfft* f) { return f->n; }
