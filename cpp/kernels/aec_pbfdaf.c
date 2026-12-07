#include "aec_pbfdaf.h"

#include <math.h>
#include <string.h>

#include "kfft.h"

#define ALIGN16(x) (((x) + 15u) & ~(size_t)15u)

struct pbfdaf {
  pbfdaf_cfg cfg;
  int B, N, K, P, M, R;
  int head;                 /* index of newest partition in the Xh ring */
  int fifo_count, fifo_rd;  /* render FIFO (blocks) */
  float avg_alpha;
  int   avg_init;
  kfft* fft;
  kcpx* W;                  /* [M][R][P][K] */
  kcpx* Xh;                 /* [R][P][K] ring over P */
  float* xbuf;              /* [R][N] last 2 blocks of reference */
  float* fifo;              /* [FIFO][R][B] */
  float* pw;                /* [K] reference power over the filter span */
  float* pavg;              /* [K] slow average of pw */
  float* tbuf;              /* [N] */
  kcpx* Y;                  /* [K] */
  kcpx* E;                  /* [K] */
  kcpx* G;                  /* [K] */
};

static int partitions(const pbfdaf_cfg* c) {
  return (int)ceilf(c->filter_ms * 1e-3f * (float)c->fs / (float)c->block);
}

static int cfg_ok(const pbfdaf_cfg* c) {
  return c && c->block > 0 && c->num_mics > 0 && c->num_refs > 0 && c->fs > 0 && c->filter_ms > 0 &&
         c->mu > 0 && c->delta >= 0 && c->avg_tau_ms > 0 && partitions(c) > 0;
}

size_t pbfdaf_mem_size(const pbfdaf_cfg* c) {
  if (!cfg_ok(c)) return 0;
  const size_t B = c->block, N = 2 * B, K = B + 1, P = partitions(c), M = c->num_mics, R = c->num_refs;
  return ALIGN16(sizeof(struct pbfdaf)) + ALIGN16(kfft_mem_size((int)N)) + ALIGN16(M * R * P * K * sizeof(kcpx)) +
         ALIGN16(R * P * K * sizeof(kcpx)) + ALIGN16(R * N * sizeof(float)) +
         ALIGN16(PBFDAF_FIFO_BLOCKS * R * B * sizeof(float)) + 2 * ALIGN16(K * sizeof(float)) +
         ALIGN16(N * sizeof(float)) + 3 * ALIGN16(K * sizeof(kcpx));
}

int pbfdaf_init(void* mem, size_t size, const pbfdaf_cfg* c, pbfdaf** out) {
  if (!cfg_ok(c) || !mem || size < pbfdaf_mem_size(c) || !out) return PBFDAF_EINVAL;
  unsigned char* p = (unsigned char*)mem;
  struct pbfdaf* s = (struct pbfdaf*)p;
  p += ALIGN16(sizeof(*s));
  s->cfg = *c;
  s->B = c->block; s->N = 2 * c->block; s->K = c->block + 1; s->P = partitions(c);
  s->M = c->num_mics; s->R = c->num_refs;
  s->avg_alpha = expf(-(float)c->block / (c->avg_tau_ms * 1e-3f * (float)c->fs));
  const size_t B = s->B, N = s->N, K = s->K, P = s->P, M = s->M, R = s->R;
  s->fft = kfft_init((int)N, p, kfft_mem_size((int)N));
  if (!s->fft) return PBFDAF_EINVAL;
  p += ALIGN16(kfft_mem_size((int)N));
#define TAKE(ptr, type, count) ptr = (type*)p; p += ALIGN16((count) * sizeof(type))
  TAKE(s->W, kcpx, M * R * P * K);
  TAKE(s->Xh, kcpx, R * P * K);
  TAKE(s->xbuf, float, R * N);
  TAKE(s->fifo, float, PBFDAF_FIFO_BLOCKS * R * B);
  TAKE(s->pw, float, K);
  TAKE(s->pavg, float, K);
  TAKE(s->tbuf, float, N);
  TAKE(s->Y, kcpx, K);
  TAKE(s->E, kcpx, K);
  TAKE(s->G, kcpx, K);
#undef TAKE
  pbfdaf_reset(s);
  *out = s;
  return PBFDAF_OK;
}

void pbfdaf_reset(pbfdaf* s) {
  const size_t B = s->B, N = s->N, K = s->K, P = s->P, M = s->M, R = s->R;
  memset(s->W, 0, M * R * P * K * sizeof(kcpx));
  memset(s->Xh, 0, R * P * K * sizeof(kcpx));
  memset(s->xbuf, 0, R * N * sizeof(float));
  memset(s->fifo, 0, PBFDAF_FIFO_BLOCKS * R * B * sizeof(float));
  s->head = 0; s->fifo_count = 0; s->fifo_rd = 0;
  memset(s->pavg, 0, K * sizeof(float));
  s->avg_init = 0;
}

int pbfdaf_partitions(const pbfdaf* s) { return s->P; }

int pbfdaf_push_render(pbfdaf* s, const float* const* ref) {
  int rc = PBFDAF_OK;
  if (s->fifo_count == PBFDAF_FIFO_BLOCKS) {           /* drop oldest */
    s->fifo_rd = (s->fifo_rd + 1) % PBFDAF_FIFO_BLOCKS;
    s->fifo_count--;
    rc = PBFDAF_REF_OVERFLOW;
  }
  const int wr = (s->fifo_rd + s->fifo_count) % PBFDAF_FIFO_BLOCKS;
  for (int r = 0; r < s->R; ++r)
    memcpy(s->fifo + ((size_t)wr * s->R + r) * s->B, ref[r], (size_t)s->B * sizeof(float));
  s->fifo_count++;
  return rc;
}

static inline kcpx* XH(pbfdaf* s, int r, int p) {     /* p = 0 newest */
  const int idx = (s->head - p + s->P) % s->P;
  return s->Xh + ((size_t)r * s->P + idx) * s->K;
}
static inline kcpx* WP(pbfdaf* s, int m, int r, int p) {
  return s->W + (((size_t)m * s->R + r) * s->P + p) * s->K;
}

int pbfdaf_process_capture(pbfdaf* s, float* const* mic, int dt_hint) {
  const int B = s->B, N = s->N, K = s->K, P = s->P;
  int rc = PBFDAF_OK, adapt = dt_hint != 1;
  /* 1. consume one render block -> newest reference partition */
  s->head = (s->head + 1) % P;
  for (int r = 0; r < s->R; ++r) {
    float* xb = s->xbuf + (size_t)r * N;
    memmove(xb, xb + B, (size_t)B * sizeof(float));
    if (s->fifo_count > 0)
      memcpy(xb + B, s->fifo + ((size_t)s->fifo_rd * s->R + r) * B, (size_t)B * sizeof(float));
    else
      memset(xb + B, 0, (size_t)B * sizeof(float));
    kfft_forward(s->fft, xb, XH(s, r, 0));
  }
  if (s->fifo_count > 0) {
    s->fifo_rd = (s->fifo_rd + 1) % PBFDAF_FIFO_BLOCKS;
    s->fifo_count--;
  } else {
    rc = PBFDAF_REF_UNDERRUN;
    adapt = 0;
  }
  /* 2. normaliser: reference power over the filter span per bin, and its slow average */
  float mean = 0.f;
  for (int k = 0; k < K; ++k) {
    float acc = 0.f;
    for (int r = 0; r < s->R; ++r)
      for (int p = 0; p < P; ++p) {
        const kcpx x = XH(s, r, p)[k];
        acc += x.r * x.r + x.i * x.i;
      }
    s->pw[k] = acc;
    s->pavg[k] = s->avg_init ? s->avg_alpha * s->pavg[k] + (1.f - s->avg_alpha) * acc : acc;
    mean += acc;
  }
  s->avg_init = 1;
  mean /= (float)K;
  for (int k = 0; k < K; ++k) s->pw[k] += s->cfg.delta * s->pavg[k] + 1e-4f * mean + 1e-12f;  /* pw := norm */
  /* 3. per mic: echo estimate, error, constrained update */
  for (int m = 0; m < s->M; ++m) {
    memset(s->Y, 0, (size_t)K * sizeof(kcpx));
    for (int r = 0; r < s->R; ++r)
      for (int p = 0; p < P; ++p) {
        const kcpx* w = WP(s, m, r, p);
        const kcpx* x = XH(s, r, p);
        for (int k = 0; k < K; ++k) {
          s->Y[k].r += w[k].r * x[k].r - w[k].i * x[k].i;
          s->Y[k].i += w[k].r * x[k].i + w[k].i * x[k].r;
        }
      }
    kfft_inverse(s->fft, s->Y, s->tbuf);
    float* d = mic[m];
    for (int n = 0; n < B; ++n) d[n] -= s->tbuf[B + n];          /* e = d - y, in place */
    if (!adapt) continue;
    memset(s->tbuf, 0, (size_t)B * sizeof(float));
    memcpy(s->tbuf + B, d, (size_t)B * sizeof(float));
    kfft_forward(s->fft, s->tbuf, s->E);
    for (int r = 0; r < s->R; ++r)
      for (int p = 0; p < P; ++p) {
        const kcpx* x = XH(s, r, p);
        for (int k = 0; k < K; ++k) {                              /* G = E X^* / norm */
          const float inv = 1.0f / s->pw[k];
          s->G[k].r = (s->E[k].r * x[k].r + s->E[k].i * x[k].i) * inv;
          s->G[k].i = (s->E[k].i * x[k].r - s->E[k].r * x[k].i) * inv;
        }
        kfft_inverse(s->fft, s->G, s->tbuf);
        memset(s->tbuf + B, 0, (size_t)B * sizeof(float));      /* gradient constraint */
        kfft_forward(s->fft, s->tbuf, s->G);
        kcpx* w = WP(s, m, r, p);
        const float mu = s->cfg.mu;
        for (int k = 0; k < K; ++k) {
          w[k].r += mu * s->G[k].r;
          w[k].i += mu * s->G[k].i;
        }
      }
  }
  return rc;
}
