#include "kstft.h"

#include <math.h>
#include <string.h>

#define ALIGN16(x) (((x) + 15u) & ~(size_t)15u)

struct kstft {
  int H, N;
  kfft* fft;
  float* win;   /* [N] */
  float* ana;   /* [N] analysis history */
  float* ola;   /* [N] overlap-add accumulator */
  float* tmp;   /* [N] */
};

size_t kstft_mem_size(int hop) {
  if (hop <= 0) return 0;
  const size_t N = 2u * (size_t)hop;
  return ALIGN16(sizeof(struct kstft)) + ALIGN16(kfft_mem_size((int)N)) + 4 * ALIGN16(N * sizeof(float));
}

kstft* kstft_init(int hop, void* mem, size_t size) {
  if (hop <= 0 || !mem || size < kstft_mem_size(hop)) return NULL;
  unsigned char* p = (unsigned char*)mem;
  struct kstft* s = (struct kstft*)p;
  p += ALIGN16(sizeof(*s));
  s->H = hop;
  s->N = 2 * hop;
  const size_t N = (size_t)s->N;
  s->fft = kfft_init(s->N, p, kfft_mem_size(s->N));
  if (!s->fft) return NULL;
  p += ALIGN16(kfft_mem_size(s->N));
  s->win = (float*)p; p += ALIGN16(N * sizeof(float));
  s->ana = (float*)p; p += ALIGN16(N * sizeof(float));
  s->ola = (float*)p; p += ALIGN16(N * sizeof(float));
  s->tmp = (float*)p;
  for (size_t n = 0; n < N; ++n) s->win[n] = sqrtf(0.5f - 0.5f * cosf(2.0f * 3.14159265358979f * (float)n / (float)N));
  kstft_reset(s);
  return s;
}

void kstft_reset(kstft* s) {
  memset(s->ana, 0, (size_t)s->N * sizeof(float));
  memset(s->ola, 0, (size_t)s->N * sizeof(float));
}

int kstft_bins(const kstft* s) { return s->H + 1; }

void kstft_analyze(kstft* s, const float* x, kcpx* X) {
  const int H = s->H, N = s->N;
  memmove(s->ana, s->ana + H, (size_t)H * sizeof(float));
  memcpy(s->ana + H, x, (size_t)H * sizeof(float));
  for (int n = 0; n < N; ++n) s->tmp[n] = s->ana[n] * s->win[n];
  kfft_forward(s->fft, s->tmp, X);
}

void kstft_synthesize(kstft* s, const kcpx* X, float* y) {
  const int H = s->H, N = s->N;
  kfft_inverse(s->fft, X, s->tmp);
  for (int n = 0; n < N; ++n) s->ola[n] += s->tmp[n] * s->win[n];
  memcpy(y, s->ola, (size_t)H * sizeof(float));
  memmove(s->ola, s->ola + H, (size_t)H * sizeof(float));
  memset(s->ola + H, 0, (size_t)H * sizeof(float));
}
