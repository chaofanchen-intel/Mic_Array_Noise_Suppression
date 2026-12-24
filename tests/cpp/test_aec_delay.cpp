#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "kernels/aec_delay.h"

namespace {

// speech-like render: white noise under a random on/off syllable envelope (60-300 ms bursts, pauses)
std::vector<float> speechlike(int fs, double seconds, unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> u(0.f, 1.f);
  const size_t N = size_t(fs * seconds);
  std::vector<float> x(N);
  size_t n = 0;
  while (n < N) {
    const size_t on = size_t(fs * (0.06 + 0.24 * u(g))), off = size_t(fs * (0.02 + 0.2 * u(g)));
    const float a = 0.05f + 0.25f * u(g);
    for (size_t i = 0; i < on && n < N; ++i, ++n) x[n] = a * std::sin(float(M_PI) * i / on) * nd(g);
    for (size_t i = 0; i < off && n < N; ++i, ++n) x[n] = 0.f;
  }
  // mild coloration (one-pole low-pass), as speech
  float y = 0.f;
  for (auto& v : x) { y = 0.6f * y + v; v = y; }
  return x;
}

// capture = soft-clipped loudspeaker, delayed by d(n), through a short decaying echo path, + noise
std::vector<float> echo_of(const std::vector<float>& r, int fs, const std::vector<std::pair<size_t, int>>& delays,
                           float noise, unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> h(size_t(fs / 50));   // 20 ms tail
  for (size_t i = 0; i < h.size(); ++i) h[i] = 0.5f * std::exp(-float(i) / (0.004f * fs)) * nd(g);
  h[0] = 0.8f;
  std::vector<float> s(r.size()), c(r.size(), 0.f);
  for (size_t n = 0; n < r.size(); ++n) s[n] = std::tanh(3.f * r[n]) / 3.f;   // loudspeaker nonlinearity
  for (size_t n = 0; n < r.size(); ++n) {
    int d = delays[0].second;
    for (const auto& [from, dd] : delays) if (n >= from) d = dd;
    double acc = 0.0;
    for (size_t k = 0; k < h.size(); ++k) {
      const long m = long(n) - d - long(k);
      if (m >= 0) acc += h[k] * s[size_t(m)];
    }
    c[n] = float(acc) + noise * nd(g);
  }
  return c;
}

struct Est {
  explicit Est(int fs, int hop) {
    dly_est_default_cfg(&cfg, fs, hop);
    mem.resize(dly_est_mem_size(&cfg));
    st = dly_est_init(mem.data(), mem.size(), &cfg);
  }
  dly_est_cfg cfg{};
  std::vector<unsigned char> mem;
  dly_est* st = nullptr;
};

}  // namespace

TEST(AecDelay, InvalidConfig) {
  dly_est_cfg c;
  dly_est_default_cfg(&c, 16000, 160);
  EXPECT_GT(dly_est_mem_size(&c), 0u);
  c.bands = 2;
  EXPECT_EQ(dly_est_mem_size(&c), 0u);
  dly_est_default_cfg(&c, 16000, 160);
  std::vector<unsigned char> mem(dly_est_mem_size(&c));
  EXPECT_EQ(dly_est_init(mem.data(), mem.size() - 1, &c), nullptr);
  ASSERT_NE(dly_est_init(mem.data(), mem.size(), &c), nullptr);
}

TEST(AecDelay, LocksOnNonlinearDelayedEcho) {
  for (int fs : {16000, 48000}) {
    const int hop = fs / 100, D = int(0.137 * fs);
    auto r = speechlike(fs, 8.0, 7);
    auto c = echo_of(r, fs, {{0, D}}, 0.003f, 11);
    Est e(fs, hop);
    ASSERT_NE(e.st, nullptr);
    long lock_block = -1;
    for (size_t b = 0; (b + 1) * hop <= r.size(); ++b) {
      dly_est_process(e.st, r.data() + b * hop, c.data() + b * hop);
      if (lock_block < 0 && dly_est_locked(e.st)) lock_block = long(b);
    }
    ASSERT_TRUE(dly_est_locked(e.st)) << fs;
    EXPECT_LE(lock_block * hop, 3 * fs) << fs;                  // locked within 3 s
    EXPECT_NEAR(dly_est_delay(e.st), D, hop) << fs;             // within one block
  }
}

TEST(AecDelay, FollowsDelayJump) {
  const int fs = 16000, hop = 160, D1 = 800, D2 = 3700;   // 50 ms -> 231 ms at 10 s
  auto r = speechlike(fs, 20.0, 3);
  auto c = echo_of(r, fs, {{0, D1}, {size_t(10 * fs), D2}}, 0.003f, 5);
  Est e(fs, hop);
  int at9 = -1;
  long relock = -1;
  for (size_t b = 0; (b + 1) * hop <= r.size(); ++b) {
    dly_est_process(e.st, r.data() + b * hop, c.data() + b * hop);
    if (b == size_t(9 * fs / hop)) at9 = dly_est_delay(e.st);
    if (b * hop > size_t(10 * fs) && relock < 0 && std::abs(dly_est_delay(e.st) - D2) <= hop) relock = long(b);
  }
  EXPECT_NEAR(at9, D1, hop);
  ASSERT_GE(relock, 0);
  EXPECT_LE(relock * hop - 10 * fs, 6 * fs);   // relocked within 6 s of the jump (tau_s 4)
  EXPECT_NEAR(dly_est_delay(e.st), D2, hop);
}

TEST(AecDelay, SilentRenderNeverLocks) {
  const int fs = 16000, hop = 160;
  std::vector<float> r(size_t(5 * fs), 0.f);
  auto c = speechlike(fs, 5.0, 9);   // near-end only
  Est e(fs, hop);
  for (size_t b = 0; (b + 1) * hop <= r.size(); ++b) EXPECT_EQ(dly_est_process(e.st, r.data() + b * hop, c.data() + b * hop), 0);
  EXPECT_FALSE(dly_est_locked(e.st));
  EXPECT_EQ(dly_est_delay(e.st), 0);
}
