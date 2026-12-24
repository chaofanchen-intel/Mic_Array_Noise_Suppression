// Runner contract tests (architecture v2 §5): non-divisible block length, file tail,
// reference interruption. Each checks output time alignment (after latency compensation) and length.
#include <gtest/gtest.h>

#include <cmath>
#include <numeric>
#include <vector>
#include <deque>
#include <filesystem>
#include <unistd.h>

#include "core/wav_io.h"
#include "io/sources.h"
#include "pipeline/block_adapter.h"
#include "pipeline/runner.h"

using namespace mapoc;

namespace {

// Temporary WAV, unique per process and test (ctest -j runs every test in its own process, in parallel), removed
// when the test ends.
struct TempWav {
  std::string path;
  TempWav(const std::string& name, int ch, int64_t n, int fs, float scale = 1.f) {
    std::vector<float> x(size_t(ch) * n);
    for (int c = 0; c < ch; ++c)
      for (int64_t i = 0; i < n; ++i) x[size_t(c) * n + i] = scale * std::sin(0.01f * float(i) * float(c + 1)) + 1e-4f * float(i % 97);
    const auto* t = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string tag = std::to_string(::getpid()) + "_" + (t ? std::string(t->test_suite_name()) + "." + t->name() : "x");
    path = (std::filesystem::temp_directory_path() / ("mapoc_" + tag + "_" + name)).string();
    write_wav(path, x.data(), ch, n, fs);
  }
  ~TempWav() { std::error_code ec; std::filesystem::remove(path, ec); }
  TempWav(const TempWav&) = delete;
  TempWav& operator=(const TempWav&) = delete;
};

// Identity module with an artificial integer delay `latency` and native block `block`.
struct DelayFn {
  int latency;
  std::vector<std::deque<float>> q;
  void operator()(AudioView in, AudioView, AudioView out, FrameCtx&) {
    if (q.empty()) q.assign(size_t(in.channels), std::deque<float>(size_t(latency), 0.f));
    for (int c = 0; c < in.channels; ++c)
      for (int i = 0; i < in.frames; ++i) {
        q[size_t(c)].push_back(in.ch(c)[i]);
        out.ch(c)[i] = q[size_t(c)].front();
        q[size_t(c)].pop_front();
      }
  }
};

void check_identity(int hop, int block, int latency, int64_t n) {
  TempWav tw("runner_in.wav", 3, n, 16000);
  WavSource src(tw.path);
  WavData ref = read_wav(tw.path);
  Runner r(src, nullptr, hop);
  std::vector<float> out;
  DelayFn fn{latency, {}};
  auto st = r.run(block, latency, 3, [&](AudioView a, AudioView b, AudioView c, FrameCtx& x) { fn(a, b, c, x); }, out, n);
  ASSERT_EQ(st.in_frames, n);
  ASSERT_EQ(st.out_frames, n);
  ASSERT_EQ(out.size(), size_t(3 * n));
  for (int c = 0; c < 3; ++c)
    for (int64_t i = 0; i < n; ++i) ASSERT_FLOAT_EQ(out[size_t(c) * n + i], ref.ch(c)[i]) << "c=" << c << " i=" << i;
}

}  // namespace

TEST(Runner, BlockEqualsHop) { check_identity(160, 160, 0, 16000); }
TEST(Runner, NonDivisibleBlockAndLatency) { check_identity(160, 300, 37, 16000); }
TEST(Runner, FileTailNotMultipleOfHopOrBlock) { check_identity(160, 512, 320, 12345); }
TEST(Runner, BlockSmallerThanHop) { check_identity(480, 128, 64, 7777); }

TEST(Runner, RefUnderrunIsFlaggedAndCounted) {
  const int64_t n = 16000;
  TempWav mp_tw("runner_mic.wav", 2, n, 16000);
  const std::string mp = mp_tw.path;
  TempWav rp_tw("runner_ref.wav", 1, n, 16000);
  const std::string rp = rp_tw.path;
  WavSource mic(mp), ref(rp);
  ref.simulate_gap(4000, 4800);  // 800 samples missing -> 5 hops of 160
  Runner r(mic, &ref, 160);
  std::vector<float> out;
  int64_t invalid_blocks = 0, invalid_with_nonzero_ref = 0;
  auto st = r.run(160, 0, 2,
                  [&](AudioView in, AudioView rf, AudioView o, FrameCtx& ctx) {
                    if (!ctx.ref_valid) {
                      invalid_blocks++;
                      for (int i = 0; i < rf.frames; ++i)
                        if (rf.ch(0)[i] != 0.f) { invalid_with_nonzero_ref++; break; }
                    }
                    for (int c = 0; c < in.channels; ++c) std::copy(in.ch(c), in.ch(c) + in.frames, o.ch(c));
                  },
                  out, n);
  EXPECT_EQ(st.ref_underrun_blocks, 5);
  EXPECT_EQ(invalid_blocks, 5);
  EXPECT_EQ(invalid_with_nonzero_ref, 0);  // zeros substituted, but flagged (not "true silence")
  EXPECT_EQ(st.out_frames, n);
}

TEST(Runner, ShortReferenceAtEofIsCounted) {
  TempWav mp_tw("runner_mic2.wav", 1, 16000, 16000);
  const std::string mp = mp_tw.path;
  TempWav rp_tw("runner_ref2.wav", 1, 12000, 16000);
  const std::string rp = rp_tw.path;
  WavSource mic(mp), ref(rp);
  Runner r(mic, &ref, 160);
  std::vector<float> out;
  auto st = r.run(160, 0, 1, [](AudioView in, AudioView, AudioView o, FrameCtx&) {
    std::copy(in.ch(0), in.ch(0) + in.frames, o.ch(0));
  }, out, 16000);
  EXPECT_GT(st.ref_short_eof, 0);  // offline item with a short reference must be detectable -> invalid sample
}

// MonoBlockAdapter: a stage with native block Bn inside a B-block stream = the same stage run directly on Bn blocks,
// delayed by D = Bn - gcd(Bn, B). The stage here is stateful (running sum) so any reordering would show.
static void check_adapter(int B, int Bn) {
  mapoc::MonoBlockAdapter a;
  a.init(B, Bn);
  const int D = a.delay();
  EXPECT_EQ(D, Bn == B ? 0 : Bn - std::gcd(Bn, B));
  const int N = 40 * B * Bn / std::gcd(B, Bn);
  std::vector<float> x(static_cast<size_t>(N)), ref(static_cast<size_t>(N)), y(static_cast<size_t>(N));
  for (int i = 0; i < N; ++i) x[size_t(i)] = float(std::sin(0.01 * i) + 0.001 * i);
  double acc = 0;                      // direct run in Bn blocks
  for (int i = 0; i < N; ++i) { acc = 0.9 * acc + x[size_t(i)]; ref[size_t(i)] = float(acc); }
  double acc2 = 0;
  auto stage = [&](float* v, int n) { EXPECT_EQ(n, Bn); for (int i = 0; i < n; ++i) { acc2 = 0.9 * acc2 + v[i]; v[i] = float(acc2); } };
  for (int s = 0; s + B <= N; s += B) {
    std::copy(x.begin() + s, x.begin() + s + B, y.begin() + s);
    a.process(y.data() + s, stage);
  }
  for (int i = 0; i < N; ++i) EXPECT_FLOAT_EQ(y[size_t(i)], i < D ? 0.f : ref[size_t(i - D)]) << i;
}
TEST(Pipeline, MonoBlockAdapterDelay) {
  check_adapter(160, 160);
  check_adapter(128, 256);
  check_adapter(160, 256);
  check_adapter(160, 128);
  check_adapter(480, 128);
}
