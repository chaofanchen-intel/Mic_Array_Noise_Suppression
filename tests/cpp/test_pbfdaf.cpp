#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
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
  pbfdaf_cfg bad{16000, 0, 6, 1, 200, 0.6f, 0.3f, 1000.f, 0, 0, 0};
  EXPECT_EQ(pbfdaf_mem_size(&bad), 0u);
  pbfdaf_cfg c{16000, 160, 6, 1, 200, 0.6f, 0.3f, 1000.f, 0, 0, 0};
  const size_t sz = pbfdaf_mem_size(&c);
  EXPECT_GT(sz, 0u);
  std::vector<unsigned char> mem(sz);
  pbfdaf* st = nullptr;
  EXPECT_EQ(pbfdaf_init(mem.data(), sz - 1, &c, &st), PBFDAF_EINVAL);
  EXPECT_EQ(pbfdaf_init(mem.data(), sz, &c, &st), PBFDAF_OK);
  EXPECT_EQ(pbfdaf_partitions(st), 20);
}

TEST(Pbfdaf, UnderrunAndOverflowCodes) {
  pbfdaf_cfg c{16000, 160, 1, 1, 50, 0.6f, 0.3f, 1000.f, 0, 0, 0};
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
  pbfdaf_cfg c{fs, B, M, 1, 60.f, 0.6f, 0.3f, 1000.f, 0, 0, 0};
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

// ---------------------------------------------------------------- two-path (vss baseline)
namespace {

struct Scene {
  int fs = 16000, B = 160, M = 2, L = 400, N = 16000 * 8;
  std::vector<float> x;                                  // far end
  std::vector<std::vector<float>> echo, near;            // per mic
};

// white far end through per-mic decaying FIRs; the path changes at `change_s` (if > 0);
// loud white near-end talk in [dt_from_s, dt_to_s) (if dt_to_s > dt_from_s)
Scene make_scene(double change_s, double dt_from_s, double dt_to_s) {
  Scene s;
  std::mt19937 rng(3);
  std::normal_distribution<float> g(0.f, 1.f);
  s.x.resize(size_t(s.N));
  for (auto& v : s.x) v = 0.1f * g(rng);
  auto path = [&](int m, unsigned seed) {
    std::mt19937 r2(seed);
    std::normal_distribution<float> g2(0.f, 1.f);
    std::vector<float> h(size_t(s.L));
    for (int k = 0; k < s.L; ++k) h[size_t(k)] = (k == 8 + m ? 0.8f : 0.f) + 0.3f * g2(r2) * std::exp(-k / 80.f);
    return h;
  };
  s.echo.assign(size_t(s.M), std::vector<float>(size_t(s.N), 0.f));
  s.near.assign(size_t(s.M), std::vector<float>(size_t(s.N), 0.f));
  for (int m = 0; m < s.M; ++m) {
    const auto h1 = path(m, 11u + unsigned(m)), h2 = path(m, 41u + unsigned(m));
    for (int n = 0; n < s.N; ++n) {
      const auto& h = (change_s > 0 && n >= int(change_s * s.fs)) ? h2 : h1;
      float acc = 0;
      for (int k = 0; k < s.L && k <= n; ++k) acc += h[size_t(k)] * s.x[size_t(n - k)];
      s.echo[size_t(m)][size_t(n)] = acc;
      const bool dt = n >= int(dt_from_s * s.fs) && n < int(dt_to_s * s.fs);
      s.near[size_t(m)][size_t(n)] = (dt ? 0.15f : 0.f) * g(rng) + 1e-4f * g(rng);
    }
  }
  return s;
}

// runs pbfdaf_vss (dt_hint unknown) and returns the residual echo e - near per mic
std::vector<std::vector<float>> residual_echo(const Scene& s, int two_path, long* fg = nullptr, long* bg = nullptr,
                                              int aumdf = 0) {
  pbfdaf_cfg c{s.fs, s.B, s.M, 1, 60.f, 0.6f, 0.3f, 1000.f, 1, two_path, aumdf};
  std::vector<unsigned char> mem(pbfdaf_mem_size(&c));
  pbfdaf* st = nullptr;
  EXPECT_EQ(pbfdaf_init(mem.data(), mem.size(), &c, &st), PBFDAF_OK);
  std::vector<std::vector<float>> e(size_t(s.M), std::vector<float>(size_t(s.N)));
  for (int m = 0; m < s.M; ++m)
    for (int n = 0; n < s.N; ++n) e[size_t(m)][size_t(n)] = s.echo[size_t(m)][size_t(n)] + s.near[size_t(m)][size_t(n)];
  for (int b = 0; b + s.B <= s.N; b += s.B) {
    const float* r[1] = {s.x.data() + b};
    std::vector<float*> mp(size_t(s.M));
    for (int m = 0; m < s.M; ++m) mp[size_t(m)] = e[size_t(m)].data() + b;
    pbfdaf_push_render(st, r);
    pbfdaf_process_capture(st, mp.data(), -1);
  }
  for (int m = 0; m < s.M; ++m)
    for (int n = 0; n < s.N; ++n) e[size_t(m)][size_t(n)] -= s.near[size_t(m)][size_t(n)];
  if (fg) *fg = pbfdaf_fg_updates(st);
  if (bg) *bg = pbfdaf_bg_resets(st);
  return e;
}

double erle_span(const Scene& s, const std::vector<std::vector<float>>& res, double a_s, double b_s) {
  double pe = 0, pr = 0;
  for (int m = 0; m < s.M; ++m)
    for (int n = int(a_s * s.fs); n < int(b_s * s.fs); ++n) {
      pe += double(s.echo[size_t(m)][size_t(n)]) * s.echo[size_t(m)][size_t(n)];
      pr += double(res[size_t(m)][size_t(n)]) * res[size_t(m)][size_t(n)];
    }
  return 10 * std::log10((pe + 1e-20) / (pr + 1e-20));
}

}  // namespace

TEST(Pbfdaf, TwoPathConverges) {
  const Scene s = make_scene(0, 0, 0);
  long fg = 0;
  const auto r = residual_echo(s, 1, &fg);
  for (const auto& v : r)
    for (float y : v) ASSERT_TRUE(std::isfinite(y));
  EXPECT_GT(erle_span(s, r, 6.0, 8.0), 25.0);
  EXPECT_GT(fg, 0) << "the foreground must take over the converging background";
}

TEST(Pbfdaf, TwoPathProtectsDuringUndetectedDoubleTalk) {
  const Scene s = make_scene(0, 4.0, 5.5);          // converged by 4 s, then 1.5 s of loud near end, no DT hint
  const auto one = residual_echo(s, 0), two = residual_echo(s, 1);
  const double e1 = erle_span(s, one, 4.0, 6.0), e2 = erle_span(s, two, 4.0, 6.0);
  std::printf("[pbfdaf] residual-echo ERLE during/after DT: single %.1f dB, two-path %.1f dB\n", e1, e2);
  EXPECT_GE(e2, e1 - 0.5);
}

TEST(Pbfdaf, TwoPathReconvergesAfterPathChange) {
  const Scene s = make_scene(4.0, 0, 0);
  long fg = 0;
  const auto r = residual_echo(s, 1, &fg);
  EXPECT_GT(erle_span(s, r, 6.5, 8.0), 20.0) << "background must be promoted after the echo path changed";
}

// AUMDF: constraining partition 0 plus all P - 1 others every block is the fully constrained filter.
// Checked on the fixed-step filter: the vss step control has discrete state changes (bootstrap -> adapted when the
// leak estimate crosses 0.03, divergence guard), so there float rounding can move a switch by a block.
TEST(Pbfdaf, AumdfFullRotationEqualsMdf) {
  const Scene s = make_scene(0, 0, 0);
  int P = 0;
  auto run = [&](int aumdf) {
    pbfdaf_cfg c{s.fs, s.B, s.M, 1, 60.f, 0.6f, 0.3f, 1000.f, 0, 0, aumdf};
    std::vector<unsigned char> mem(pbfdaf_mem_size(&c));
    pbfdaf* st = nullptr;
    EXPECT_EQ(pbfdaf_init(mem.data(), mem.size(), &c, &st), PBFDAF_OK);
    P = pbfdaf_partitions(st);
    std::vector<std::vector<float>> e = s.echo;
    for (int b = 0; b + s.B <= s.N; b += s.B) {
      const float* r[1] = {s.x.data() + b};
      std::vector<float*> mp(size_t(s.M));
      for (int m = 0; m < s.M; ++m) mp[size_t(m)] = e[size_t(m)].data() + b;
      pbfdaf_push_render(st, r);
      pbfdaf_process_capture(st, mp.data(), -1);
    }
    return e;
  };
  const auto a = run(0), c1 = run(1);
  const auto b = run(P - 1);
  ASSERT_GE(P, 3);
  double peak = 0, diff = 0, diff1 = 0;
  for (int m = 0; m < s.M; ++m)
    for (int n = 0; n < s.N; ++n) {
      peak = std::max(peak, double(std::fabs(s.echo[size_t(m)][size_t(n)])));
      diff = std::max(diff, double(std::fabs(a[size_t(m)][size_t(n)] - b[size_t(m)][size_t(n)])));
      diff1 = std::max(diff1, double(std::fabs(a[size_t(m)][size_t(n)] - c1[size_t(m)][size_t(n)])));
    }
  EXPECT_LT(diff, 1e-4 * peak);
  EXPECT_GT(diff1, 1e-3 * peak) << "k = 1 must be a different filter";
}

// SpeexDSP's k = 1 rotation converges like MDF and survives double talk
TEST(Pbfdaf, AumdfConverges) {
  const Scene s = make_scene(0, 4.0, 5.0);
  long fg = 0;
  const auto r = residual_echo(s, 1, &fg, nullptr, 1);
  for (const auto& v : r)
    for (float y : v) ASSERT_TRUE(std::isfinite(y));
  EXPECT_GT(erle_span(s, r, 2.5, 4.0), 25.0);
  EXPECT_GT(erle_span(s, r, 6.0, 8.0), 25.0);
  EXPECT_GT(fg, 0);
}
