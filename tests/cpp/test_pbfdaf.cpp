#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "kernels/aec_pbfdaf.h"

namespace {

double erle_db(const std::vector<float>& d, const std::vector<float>& e, size_t from) {
  double pd = 0, pe = 0;
  for (size_t i = from; i < d.size(); ++i) { pd += double(d[i]) * d[i]; pe += double(e[i]) * e[i]; }
  return 10 * std::log10((pd + 1e-20) / (pe + 1e-20));
}

}  // namespace

TEST(Pbfdaf, MemSizeAndInvalidConfig) {
  pbfdaf_cfg bad{16000, 0, 6, 1, 200, 0.6f, 0.3f, 1000.f};
  EXPECT_EQ(pbfdaf_mem_size(&bad), 0u);
  pbfdaf_cfg c{16000, 160, 6, 1, 200, 0.6f, 0.3f, 1000.f};
  const size_t sz = pbfdaf_mem_size(&c);
  EXPECT_GT(sz, 0u);
  std::vector<unsigned char> mem(sz);
  pbfdaf* st = nullptr;
  EXPECT_EQ(pbfdaf_init(mem.data(), sz - 1, &c, &st), PBFDAF_EINVAL);
  EXPECT_EQ(pbfdaf_init(mem.data(), sz, &c, &st), PBFDAF_OK);
  EXPECT_EQ(pbfdaf_partitions(st), 20);
}

TEST(Pbfdaf, UnderrunAndOverflowCodes) {
  pbfdaf_cfg c{16000, 160, 1, 1, 50, 0.6f, 0.3f, 1000.f};
  std::vector<unsigned char> mem(pbfdaf_mem_size(&c));
  pbfdaf* st = nullptr;
  ASSERT_EQ(pbfdaf_init(mem.data(), mem.size(), &c, &st), PBFDAF_OK);
  std::vector<float> mic(160, 0.1f), ref(160, 0.2f);
  float* m[1] = {mic.data()};
  const float* r[1] = {ref.data()};
  EXPECT_EQ(pbfdaf_process_capture(st, m, -1), PBFDAF_REF_UNDERRUN);
  for (int i = 0; i < PBFDAF_FIFO_BLOCKS; ++i) EXPECT_EQ(pbfdaf_push_render(st, r), PBFDAF_OK);
  EXPECT_EQ(pbfdaf_push_render(st, r), PBFDAF_REF_OVERFLOW);
}

// M=6 mics, R=1: each mic sees the reference through its own random decaying FIR (+ small noise).
TEST(Pbfdaf, ConvergesPerMicOnWhiteReference) {
  const int fs = 16000, B = 160, M = 6, L = 800, N = fs * 6;
  std::mt19937 rng(7);
  std::normal_distribution<float> g(0.f, 1.f);
  std::vector<float> x(N);
  for (auto& v : x) v = 0.1f * g(rng);
  std::vector<std::vector<float>> h(M, std::vector<float>(L));
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < L; ++k) h[m][size_t(k)] = (k == 10 + m ? 1.f : 0.f) + 0.3f * g(rng) * std::exp(-k / 120.f);
  std::vector<std::vector<float>> d(M, std::vector<float>(N, 0.f));
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      float acc = 0;
      for (int k = 0; k < L && k <= n; ++k) acc += h[m][size_t(k)] * x[size_t(n - k)];
      d[m][size_t(n)] = acc + 1e-4f * g(rng);
    }
  pbfdaf_cfg c{fs, B, M, 1, 60.f, 0.6f, 0.3f, 1000.f};
  std::vector<unsigned char> mem(pbfdaf_mem_size(&c));
  pbfdaf* st = nullptr;
  ASSERT_EQ(pbfdaf_init(mem.data(), mem.size(), &c, &st), PBFDAF_OK);
  std::vector<std::vector<float>> e = d;
  for (int b = 0; b + B <= N; b += B) {
    const float* r[1] = {x.data() + b};
    float* mp[M];
    for (int m = 0; m < M; ++m) mp[m] = e[m].data() + b;
    ASSERT_EQ(pbfdaf_push_render(st, r), PBFDAF_OK);
    ASSERT_EQ(pbfdaf_process_capture(st, mp, -1), PBFDAF_OK);
  }
  for (int m = 0; m < M; ++m) EXPECT_GT(erle_db(d[m], e[m], size_t(fs * 4)), 30.0) << "mic " << m;
}
