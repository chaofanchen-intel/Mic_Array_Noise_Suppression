// Streaming helpers: DelayLine, MonoBlockAdapter, and the spectral entry point of the residual-echo post-filter.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "core/delay_line.h"
#include "core/module.h"
#include "kernels/kstft.h"
#include "kernels/res_pf.h"
#include "pipeline/block_adapter.h"

using namespace mapoc;

TEST(DelayLine, DelaysAcrossBlocksAndInPlace) {
  for (int D : {0, 1, 7, 160, 333}) {
    DelayLine dl;
    dl.init(D);
    const int B = 160, N = 20 * B;
    std::vector<float> x(N), y(N);
    for (int n = 0; n < N; ++n) x[size_t(n)] = float(n + 1);
    for (int b = 0; b < N; b += B) {
      std::copy(x.begin() + b, x.begin() + b + B, y.begin() + b);
      dl.process(y.data() + b, y.data() + b, B);   // in place
    }
    for (int n = 0; n < N; ++n) ASSERT_EQ(y[size_t(n)], n < D ? 0.f : x[size_t(n - D)]) << "D=" << D << " n=" << n;
    dl.reset();
    float z = 5.f, o = -1.f;
    dl.process(&z, &o, 1);
    EXPECT_EQ(o, D ? 0.f : 5.f);
  }
}

TEST(MonoBlockAdapter, DelayIsDeclaredValue) {
  MonoBlockAdapter a;
  a.init(160, 128);   // outer 10 ms, inner 8 ms at 16 kHz
  const int D = a.delay(), N = 50 * 160;
  std::vector<float> x(N), y(N);
  for (int n = 0; n < N; ++n) x[size_t(n)] = float(n + 1);
  y = x;
  for (int b = 0; b < N; b += 160) a.process(y.data() + b, [](float*, int) {});   // identity stage
  for (int n = 0; n < N; ++n) ASSERT_EQ(y[size_t(n)], n < D ? 0.f : x[size_t(n - D)]);
}

// res_pf_process == analysis + res_pf_process_spec + synthesis on the host's spectra (fused structure B relies on it)
TEST(ResPf, SpectralFormMatchesTimeForm) {
  const int fs = 16000, hop = 160, N = 200 * hop;
  std::mt19937 rng(5);
  std::normal_distribution<float> g(0.f, 1.f);
  std::vector<float> e(N), y(N);
  for (int n = 0; n < N; ++n) { y[size_t(n)] = 0.1f * g(rng); e[size_t(n)] = 0.3f * y[size_t(n)] + 0.02f * g(rng); }
  res_pf_cfg c;
  res_pf_default_cfg(&c, fs, hop);
  const size_t sz = res_pf_mem_size(&c);
  std::vector<unsigned char> m1(sz), m2(sz);
  res_pf* a = res_pf_init(m1.data(), sz, &c);
  res_pf* b = res_pf_init(m2.data(), sz, &c);
  ASSERT_TRUE(a && b);
  const size_t ksz = kstft_mem_size(hop);
  std::vector<unsigned char> k1(ksz), k2(ksz);
  kstft* se = kstft_init(hop, k1.data(), ksz);
  kstft* sy = kstft_init(hop, k2.data(), ksz);
  std::vector<kcpx> E(size_t(hop + 1)), Y(size_t(hop + 1));
  std::vector<float> o1(static_cast<size_t>(hop)), o2(static_cast<size_t>(hop));
  double maxd = 0;
  for (int t = 0; t + hop <= N; t += hop) {
    res_pf_process(a, e.data() + t, y.data() + t, o1.data());
    kstft_analyze(se, e.data() + t, E.data());
    kstft_analyze(sy, y.data() + t, Y.data());
    res_pf_process_spec(b, E.data(), Y.data());
    kstft_synthesize(se, E.data(), o2.data());
    for (int i = 0; i < hop; ++i) maxd = std::max(maxd, double(std::fabs(o1[size_t(i)] - o2[size_t(i)])));
  }
  EXPECT_EQ(maxd, 0.0);
  EXPECT_LT(res_pf_mean_gain_db(b), -1.f);   // it did suppress
}

// Beamformer spectral access: process_spectral() + synthesize() == process(); shadow spectra consistent with
// process_shadow() (the fused structure B path of the pipeline relies on both)
TEST(MvdrBf, SpectralAccessMatchesProcess) {
  const int fs = 16000, hop = 160, M = 4, N = 150 * hop;
  ArrayGeometry geom;
  for (int m = 0; m < M; ++m) {
    const float a = 6.2831853f * m / M;
    geom.mic_xyz_m.push_back({0.03f * std::cos(a), 0.03f * std::sin(a), 0.f});
  }
  std::mt19937 rng(9);
  std::normal_distribution<float> g(0.f, 1.f);
  AudioBuf x(M, N), z(M, N);
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) { x.ch(m)[n] = 0.1f * g(rng); z.ch(m)[n] = 0.05f * g(rng); }
  Params p;
  p.kv["shadows"] = "1";
  auto a = make_bf("mvdr"), b = make_bf("mvdr");
  StreamInfo si{fs, hop, M, 0, &geom};
  a->prepare(si, p);
  b->prepare(si, p);
  ASSERT_TRUE(b->supports_spectral());
  AudioBuf oa(1, hop), ob(1, hop), sa(1, hop), sb(1, hop);
  std::vector<unsigned char> kmem(kstft_mem_size(hop));
  kstft* syn = kstft_init(hop, kmem.data(), kmem.size());
  double d_out = 0, d_sh = 0;
  for (int t = 0; t + hop <= N; t += hop) {
    AudioView xv = x.view(t, hop), zv = z.view(t, hop);
    FrameCtx c1, c2;
    c1.oracle_doa = c2.oracle_doa = Doa{30.f, 0.f, 1.f};
    a->process(xv, oa.view(), c1);
    a->process_shadow(0, zv, sa.view());
    b->synthesize(b->process_spectral(xv, c2), ob.view());
    const float* S = b->shadow_spectral(0, zv);   // synthesised with a fresh kstft == process_shadow()
    ASSERT_NE(S, nullptr);
    ASSERT_NE(b->shadow_mic_spectrum(0, 0), nullptr);
    ASSERT_NE(b->mic_spectrum(0), nullptr);
    kstft_synthesize(syn, reinterpret_cast<const kcpx*>(S), sb.ch(0));
    for (int i = 0; i < hop; ++i) {
      d_out = std::max(d_out, double(std::fabs(oa.ch(0)[i] - ob.ch(0)[i])));
      d_sh = std::max(d_sh, double(std::fabs(sa.ch(0)[i] - sb.ch(0)[i])));
    }
  }
  EXPECT_EQ(d_out, 0.0);
  EXPECT_EQ(d_sh, 0.0);
}
