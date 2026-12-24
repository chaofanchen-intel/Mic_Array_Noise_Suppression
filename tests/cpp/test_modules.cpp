// Baseline module tests on synthetic far-field scenes (self-contained, no dataset needed).
//   * kstft perfect reconstruction (delay = hop)
//   * NS: noise reduction on noise-only segments, target preserved; measured latency of library NS
//   * DoA: SRP-PHAT / GCC-PHAT on a 6-mic UCA, white-noise source, several azimuths
//   * BF: DAS / MPDR distortionless (shadow of the target == target at ref mic), interference suppression, WNG
//   * AEC: M=6, R=1, M->M -- ERLE after convergence, no cross-mic leakage (echo injected on one mic only),
//          double-talk robustness (near-end kept), reset() == fresh instance
#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "core/module.h"
#include "kernels/kstft.h"

using namespace mapoc;

namespace {

constexpr float kPi = 3.14159265358979f;
using Sig = std::vector<float>;
using Multi = std::vector<Sig>;

Sig white(int n, float std, unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<float> d(0.f, std);
  Sig x(static_cast<size_t>(n));
  for (auto& v : x) v = d(g);
  return x;
}

// speech-like: AM-modulated (4 Hz syllables, pauses) harmonic + noise
Sig speechlike(int n, int fs, unsigned seed, float f0 = 140.f) {
  Sig x(static_cast<size_t>(n));
  Sig w = white(n, 0.3f, seed);
  double ph = 0;
  for (int i = 0; i < n; ++i) {
    const float t = float(i) / fs;
    const float env = std::pow(std::max(0.f, std::sin(2 * kPi * 4.f * t + 0.3f * float(seed % 7))), 2.f) *
                      (std::sin(2 * kPi * 0.25f * t + float(seed % 5)) > -0.3f ? 1.f : 0.f);
    ph += 2 * kPi * f0 * (1 + 0.1f * std::sin(2 * kPi * 0.7f * t)) / fs;
    float v = 0;
    for (int k = 1; k * f0 < 0.45f * fs && k < 30; ++k) v += std::sin(float(k) * float(ph)) / float(k);
    x[size_t(i)] = 0.3f * env * (v + w[size_t(i)]);
  }
  return x;
}

// windowed-sinc fractional delay (in samples, >= 32)
Sig fdelay(const Sig& x, double d) {
  const int L = 32;
  Sig y(x.size(), 0.f);
  const int di = int(std::floor(d));
  const double fr = d - di;
  std::vector<double> h(2 * L + 1);
  for (int k = -L; k <= L; ++k) {
    const double t = k - fr;
    const double s = std::abs(t) < 1e-9 ? 1.0 : std::sin(M_PI * t) / (M_PI * t);
    h[size_t(k + L)] = s * (0.5 + 0.5 * std::cos(M_PI * t / (L + 1)));
  }
  for (size_t n = 0; n < x.size(); ++n) {
    double acc = 0;
    for (int k = -L; k <= L; ++k) {
      const long i = long(n) - di - k;
      if (i >= 0 && i < long(x.size())) acc += h[size_t(k + L)] * x[size_t(i)];
    }
    y[n] = float(acc);
  }
  return y;
}

std::vector<std::array<float, 3>> uca(int M, float r) {
  std::vector<std::array<float, 3>> g;
  for (int m = 0; m < M; ++m) g.push_back({r * std::cos(2 * kPi * m / M), r * std::sin(2 * kPi * m / M), 0.f});
  return g;
}

// plane wave from az (el=0): mic m receives s(t - t_m), t_m = -(r_m.u)/c ; base delay 40 samples
Multi plane_wave(const Sig& s, const std::vector<std::array<float, 3>>& g, float az_deg, int fs) {
  Multi out;
  const float u0 = std::cos(az_deg * kPi / 180.f), u1 = std::sin(az_deg * kPi / 180.f);
  for (auto& p : g) out.push_back(fdelay(s, 40.0 - (p[0] * u0 + p[1] * u1) / 343.0 * fs));
  return out;
}

double power(const Sig& x, size_t a = 0, size_t b = 0) {
  if (!b) b = x.size();
  double acc = 0;
  for (size_t i = a; i < b; ++i) acc += double(x[i]) * x[i];
  return acc / double(std::max<size_t>(1, b - a));
}

// run a block module over planar multichannel data with block size B (frames multiple of B)
template <class F>
void blocks(int n, int B, F f) {
  for (int s = 0; s + B <= n; s += B) f(s);
}

AudioView view_of(Multi& x, int start, int B, std::vector<float>& tmp) {
  const int C = int(x.size());
  tmp.resize(size_t(C) * B);
  for (int c = 0; c < C; ++c) std::copy(x[size_t(c)].begin() + start, x[size_t(c)].begin() + start + B, tmp.begin() + size_t(c) * B);
  return {tmp.data(), C, B, B};
}

int best_lag(const Sig& a, const Sig& b, int max_lag) {  // b ~ a delayed by lag
  int best = 0;
  double bv = -1e300;
  for (int l = 0; l <= max_lag; ++l) {
    double acc = 0;
    for (size_t i = size_t(l); i < a.size(); ++i) acc += double(b[i]) * a[i - size_t(l)];
    if (acc > bv) { bv = acc; best = l; }
  }
  return best;
}

}  // namespace

// ---------------------------------------------------------------- STFT

TEST(Kstft, PerfectReconstructionWithHopDelay) {
  for (int hop : {160, 480}) {
    std::vector<std::byte> mem(kstft_mem_size(hop));
    kstft* s = kstft_init(hop, mem.data(), mem.size());
    ASSERT_NE(s, nullptr);
    Sig x = white(hop * 50, 0.1f, 1), y(x.size());
    std::vector<kcpx> X(size_t(hop + 1));
    for (int b = 0; b < 50; ++b) {
      kstft_analyze(s, x.data() + b * hop, X.data());
      kstft_synthesize(s, X.data(), y.data() + b * hop);
    }
    for (size_t i = size_t(2 * hop); i < x.size(); ++i) ASSERT_NEAR(y[i], x[i - size_t(hop)], 1e-5) << hop << " " << i;
  }
}

// ---------------------------------------------------------------- NS

namespace {
struct NsResult { double nr_db, tgt_corr; int lag; };

NsResult run_ns(const std::string& type, int fs, const std::string& params = "") {
  const int n = fs * 6, B0 = fs / 100;
  Sig clean = speechlike(n, fs, 3);
  for (int i = 0; i < fs * 2; ++i) clean[size_t(i)] = 0.f;   // first 2 s noise only
  Sig noise = white(n, 0.02f, 9);
  Sig mix(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) mix[size_t(i)] = clean[size_t(i)] + noise[size_t(i)];
  auto ns = make_ns(type);
  StreamInfo si{fs, B0, 1, 0, nullptr};
  ns->prepare(si, Params::parse(params));
  const int B = ns->block_samples() ? ns->block_samples() : B0;
  Multi io{mix};
  FrameCtx ctx;
  blocks(n, B, [&](int s) { AudioView v{io[0].data() + s, 1, B, B}; ns->process(v, ctx); });
  const Sig& y = io[0];
  NsResult r{};
  r.lag = best_lag(clean, y, 2 * B0 + 400);
  // noise reduction measured on 1.2-1.9 s (after the noise tracker has settled, before speech)
  r.nr_db = 10 * std::log10(power(mix, size_t(fs * 1.2), size_t(fs * 1.9)) / (power(y, size_t(fs * 1.2), size_t(fs * 1.9)) + 1e-20));
  double num = 0, da = 0, db = 0;
  for (int i = fs * 3; i + r.lag < n; ++i) {
    num += double(clean[size_t(i)]) * y[size_t(i + r.lag)];
    da += double(clean[size_t(i)]) * clean[size_t(i)];
    db += double(y[size_t(i + r.lag)]) * y[size_t(i + r.lag)];
  }
  r.tgt_corr = num / std::sqrt(da * db + 1e-30);
  std::printf("[ns] %-10s fs=%d  NR(noise-only)=%.1f dB  corr(target)=%.3f  measured lag=%d (module latency=%d)\n",
              type.c_str(), fs, r.nr_db, r.tgt_corr, r.lag, ns->latency_samples());
  return r;
}
}  // namespace

TEST(Ns, ImcraFamilyReducesNoiseAndKeepsTarget) {
  for (int fs : {16000, 48000})
    for (auto t : {"omlsa", "lsa", "wiener"}) {
      auto r = run_ns(t, fs);
      EXPECT_GT(r.nr_db, 10.0) << t << " " << fs;
      EXPECT_GT(r.tgt_corr, 0.9) << t << " " << fs;
      EXPECT_EQ(r.lag, fs / 100) << "latency must equal one hop";
    }
}

TEST(Ns, ImcraFamilyFiniteAfterDigitalSilence) {
  // DNS 5 speakerphone clips start with exact zeros; the noise PSD then sits at its floor and the first loud
  // frame used to overflow the a-posteriori SNR (NaN for the rest of the file).
  for (int fs : {16000, 48000})
    for (auto t : {"omlsa", "lsa", "wiener"}) {
      const int n = fs * 3, B0 = fs / 100;
      Sig x = speechlike(n, fs, 5);
      Sig noise = white(n, 0.02f, 11);
      for (int i = 0; i < n; ++i) x[size_t(i)] = i < fs / 2 ? 0.f : 0.5f * x[size_t(i)] + noise[size_t(i)];
      auto ns = make_ns(t);
      StreamInfo si{fs, B0, 1, 0, nullptr};
      ns->prepare(si, Params::parse(""));
      Multi io{x};
      FrameCtx ctx;
      blocks(n, B0, [&](int s) { AudioView v{io[0].data() + s, 1, B0, B0}; ns->process(v, ctx); });
      size_t bad = 0;
      for (float y : io[0]) bad += !std::isfinite(y);
      EXPECT_EQ(bad, 0u) << t << " " << fs;
      EXPECT_GT(power(io[0], size_t(fs), size_t(n)), 0.0) << t << " " << fs;
    }
}

#ifdef MAPOC_WITH_SPEEX
TEST(Ns, SpeexPreprocess) {
  for (int fs : {16000, 48000}) {
    auto r = run_ns("speex_ns", fs);
    EXPECT_GT(r.nr_db, 6.0);
    EXPECT_GT(r.tgt_corr, 0.85);
    EXPECT_EQ(r.lag, fs / 100);
  }
}
#endif
#ifdef MAPOC_WITH_WEBRTC
TEST(Ns, WebrtcNs) {
  // WebRTC's speech/noise model partly treats the synthetic harmonic bursts as noise -> loose target check;
  // the important checks are noise reduction and the declared latency == measured alignment.
  for (int fs : {16000, 48000}) {
    auto r = run_ns("webrtc_ns", fs);
    EXPECT_GT(r.nr_db, 6.0);
    EXPECT_GT(r.tgt_corr, 0.5);
    EXPECT_EQ(r.lag, fs == 16000 ? 96 : 334);
  }
}
#endif

// ---------------------------------------------------------------- DoA

TEST(Doa, SrpAndGccOnUca6) {
  const int fs = 16000, n = fs * 2, hop = 160;
  ArrayGeometry geom;
  geom.mic_xyz_m = uca(6, 0.0463f);
  for (auto type : {"srp_phat", "gcc_phat"})
    for (float az : {-150.f, -60.f, 0.f, 37.f, 120.f}) {
      Sig s = white(n, 0.1f, 5);
      Multi x = plane_wave(s, geom.mic_xyz_m, az, fs);
      for (size_t m = 0; m < x.size(); ++m) {
        Sig nn = white(n, 0.01f, 100 + unsigned(m));
        for (int i = 0; i < n; ++i) x[m][size_t(i)] += nn[size_t(i)];
      }
      auto doa = make_doa(type);
      StreamInfo si{fs, hop, 6, 0, &geom};
      doa->prepare(si, Params::parse("update_ms=100,f_hi_hz=6000,gate_db=0"));   // stationary source: no gate
      FrameCtx ctx;
      ctx.doa.reserve(4);
      std::vector<float> tmp;
      float last_az = 999;
      blocks(n, hop, [&](int st) {
        ctx.doa.clear();
        doa->process(view_of(x, st, hop, tmp), ctx);
        if (!ctx.doa.empty()) last_az = ctx.doa[0].az_deg;
      });
      const float err = std::abs(std::remainder(last_az - az, 360.f));
      EXPECT_LT(err, 3.f) << type << " az=" << az << " est=" << last_az;
    }
}

namespace {
// talker A (speech-like bursts) at az_a over [0, n); talker B at az_b over [b_from, b_to) samples; low white floor.
// Returns (time s, az) of every DoA output with the given params.
std::vector<std::pair<double, float>> doa_track_run(const std::string& params, float az_a, float az_b, int b_from,
                                                    int b_to, float b_gain, int n, bool a_stops_at_b = false) {
  const int fs = 16000, hop = 160;
  ArrayGeometry geom;
  geom.mic_xyz_m = uca(6, 0.0463f);
  Sig sa = speechlike(n, fs, 21), sb = speechlike(n, fs, 22, 210.f);
  for (int i = 0; i < n; ++i) {
    if (a_stops_at_b && i >= b_from) sa[size_t(i)] = 0.f;
    sb[size_t(i)] = (i >= b_from && i < b_to) ? b_gain * sb[size_t(i)] : 0.f;
  }
  Multi xa = plane_wave(sa, geom.mic_xyz_m, az_a, fs), xb = plane_wave(sb, geom.mic_xyz_m, az_b, fs), x = xa;
  for (size_t m = 0; m < x.size(); ++m) {
    Sig nn = white(n, 0.002f, 300 + unsigned(m));
    for (int i = 0; i < n; ++i) x[m][size_t(i)] += xb[m][size_t(i)] + nn[size_t(i)];
  }
  auto doa = make_doa("srp_phat");
  StreamInfo si{fs, hop, 6, 0, &geom};
  doa->prepare(si, Params::parse("update_ms=100,f_hi_hz=6000" + params));
  FrameCtx ctx;
  std::vector<float> tmp;
  std::vector<std::pair<double, float>> out;
  blocks(n, hop, [&](int st) {
    ctx.doa.clear();
    doa->process(view_of(x, st, hop, tmp), ctx);
    if (!ctx.doa.empty()) out.emplace_back(double(st + hop) / fs, ctx.doa[0].az_deg);
  });
  return out;
}
float az_err(float a, float b) { return std::abs(std::remainder(a - b, 360.f)); }
}  // namespace

TEST(Doa, TrackerRejectsShortInterfererBurst) {
  const int fs = 16000, n = fs * 3;
  // 0.3 s burst of a louder talker at -100 deg while the target at 40 deg keeps talking
  auto raw = doa_track_run(",track=0,gate_db=0", 40.f, -100.f, int(1.5 * fs), int(1.8 * fs), 3.f, n);
  auto trk = doa_track_run("", 40.f, -100.f, int(1.5 * fs), int(1.8 * fs), 3.f, n);
  float raw_max = 0.f, trk_max = 0.f;
  for (auto& [t, az] : raw) if (t > 0.6) raw_max = std::max(raw_max, az_err(az, 40.f));
  for (auto& [t, az] : trk) if (t > 0.6) trk_max = std::max(trk_max, az_err(az, 40.f));
  std::printf("[doa] max error after acquisition: raw %.1f deg, tracked %.1f deg (%zu / %zu outputs)\n", raw_max,
              trk_max, raw.size(), trk.size());
  EXPECT_GT(raw_max, 30.f) << "the burst must disturb the per-update estimate (otherwise the test is vacuous)";
  EXPECT_LT(trk_max, 10.f);
  EXPECT_GT(trk.size(), size_t(20));
}

TEST(Doa, TrackerSwitchesToAPersistentNewDirection) {
  const int fs = 16000, n = fs * 5;
  // the talker changes from 40 deg to -100 deg at 1.5 s and stays there. The cross-spectrum averaging alone delays
  // the per-update estimate by about 1 s, so the tracker is judged against the raw switch time: it may add the
  // confirmation updates (plus margin), and must then stay on the new direction. Regression: an in-gate sidelobe
  // near the old direction used to keep the track from switching.
  auto trk = doa_track_run("", 40.f, -100.f, int(1.5 * fs), n, 1.f, n, true);
  auto raw = doa_track_run(",track=0,gate_db=0", 40.f, -100.f, int(1.5 * fs), n, 1.f, n, true);
  auto first_on = [](const std::vector<std::pair<double, float>>& v) {
    for (auto& [t, az] : v) if (t > 1.5 && az_err(az, -100.f) < 10.f) return t;
    return 1e9;
  };
  const double t_raw = first_on(raw), t_trk = first_on(trk);
  float late = 0.f;
  for (auto& [t, az] : trk) if (t > t_trk) late = std::max(late, az_err(az, -100.f));
  std::printf("[doa] switch at %.2f s (raw %.2f s), max error after the switch %.1f deg\n", t_trk, t_raw, late);
  ASSERT_LT(t_raw, 3.0) << "the raw estimate must see the new direction (otherwise the test is vacuous)";
  EXPECT_LE(t_trk - t_raw, 1.0) << "tracker must follow a direction that persists for > track_confirm updates";
  EXPECT_LT(late, 10.f);
}

// ---------------------------------------------------------------- BF

TEST(Bf, DistortionlessAndSuppression) {
  const int fs = 16000, n = fs * 4, hop = 160, M = 6;
  ArrayGeometry geom;
  geom.mic_xyz_m = uca(M, 0.0463f);
  Sig s = speechlike(n, fs, 11), v = white(n, 0.05f, 12);
  Multi tgt = plane_wave(s, geom.mic_xyz_m, 30.f, fs), itf = plane_wave(v, geom.mic_xyz_m, -100.f, fs);
  Multi mix(static_cast<size_t>(M), Sig(static_cast<size_t>(n), 0.f));
  for (int m = 0; m < M; ++m)
    for (int i = 0; i < n; ++i) mix[size_t(m)][size_t(i)] = tgt[size_t(m)][size_t(i)] + itf[size_t(m)][size_t(i)];
  double gain_das = 0, gain_mpdr = 0;
  for (auto type : {"das", "mpdr"}) {
    auto bf = make_bf(type);
    StreamInfo si{fs, hop, M, 0, &geom};
    bf->prepare(si, Params::parse("ref_mic=0,shadows=2,loading=0.01"));
    FrameCtx ctx;
    ctx.oracle_doa = Doa{30.f, 0.f, 1.f};
    Sig y(static_cast<size_t>(n)), ys(static_cast<size_t>(n)), yi(static_cast<size_t>(n));
    std::vector<float> t1, t2, t3;
    blocks(n, hop, [&](int st) {
      AudioView o{y.data() + st, 1, hop, hop}, os{ys.data() + st, 1, hop, hop}, oi{yi.data() + st, 1, hop, hop};
      bf->process(view_of(mix, st, hop, t1), o, ctx);
      bf->process_shadow(0, view_of(tgt, st, hop, t2), os);
      bf->process_shadow(1, view_of(itf, st, hop, t3), oi);
    });
    // shadow target vs target at ref mic, delayed by hop
    double e = 0, p = 0;
    for (int i = fs; i < n; ++i) {
      const double d = ys[size_t(i)] - tgt[0][size_t(i - hop)];
      e += d * d;
      p += double(tgt[0][size_t(i - hop)]) * tgt[0][size_t(i - hop)];
    }
    const double sdr = 10 * std::log10(p / (e + 1e-30));
    const double sup = 10 * std::log10(power(itf[0], size_t(fs), size_t(n)) / power(yi, size_t(fs), size_t(n)));
    std::printf("[bf] %-5s target SDR (shadow) = %.1f dB  interference suppression = %.1f dB  WNG = %.2f dB\n", type, sdr,
                sup, bf->mean_wng_db());
    EXPECT_GT(sdr, 20.0) << type;
    if (std::string(type) == "das") {
      gain_das = sup;
      EXPECT_NEAR(bf->mean_wng_db(), 10 * std::log10(double(M)), 0.1);
    } else {
      gain_mpdr = sup;
    }
  }
  EXPECT_GT(gain_mpdr, gain_das + 6.0);
}

namespace {
Multi plane_wave3(const Sig& s, const std::vector<std::array<float, 3>>& g, float az_deg, float el_deg, int fs) {
  const float az = az_deg * kPi / 180.f, el = el_deg * kPi / 180.f;
  const float u0 = std::cos(el) * std::cos(az), u1 = std::cos(el) * std::sin(az), u2 = std::sin(el);
  Multi out;
  for (auto& p : g) out.push_back(fdelay(s, 40.0 - (p[0] * u0 + p[1] * u1 + p[2] * u2) / 343.0 * fs));
  return out;
}

struct BfResult { double sdr, sup, wng; };

// Runs `type` on mix = tgt + noise; shadows give target distortion (SDR vs tgt[0]) and noise suppression.
BfResult run_bf_case(const std::string& type, const std::string& params, ArrayGeometry& geom, Multi& tgt, Multi& nz,
                     int fs, int hop, int skip) {
  const int M = int(tgt.size()), n = int(tgt[0].size());
  Multi mix(static_cast<size_t>(M), Sig(static_cast<size_t>(n), 0.f));
  for (int m = 0; m < M; ++m)
    for (int i = 0; i < n; ++i) mix[size_t(m)][size_t(i)] = tgt[size_t(m)][size_t(i)] + nz[size_t(m)][size_t(i)];
  auto bf = make_bf(type);
  StreamInfo si{fs, hop, M, 0, &geom};
  bf->prepare(si, Params::parse("ref_mic=0,shadows=2," + params));
  FrameCtx ctx;
  ctx.oracle_doa = Doa{30.f, 0.f, 1.f};
  Sig y(static_cast<size_t>(n)), ys(static_cast<size_t>(n)), yi(static_cast<size_t>(n));
  std::vector<float> t1, t2, t3, t4;
  blocks(n, hop, [&](int st) {
    AudioView o{y.data() + st, 1, hop, hop}, os{ys.data() + st, 1, hop, hop}, oi{yi.data() + st, 1, hop, hop};
    if (bf->wants_oracle_noise()) bf->push_noise(view_of(nz, st, hop, t4));
    bf->process(view_of(mix, st, hop, t1), o, ctx);
    bf->process_shadow(0, view_of(tgt, st, hop, t2), os);
    bf->process_shadow(1, view_of(nz, st, hop, t3), oi);
  });
  double e = 0, p = 0;
  for (int i = skip; i < n; ++i) {
    const double d = ys[size_t(i)] - tgt[0][size_t(i - hop)];
    e += d * d;
    p += double(tgt[0][size_t(i - hop)]) * tgt[0][size_t(i - hop)];
  }
  BfResult r{10 * std::log10(p / (e + 1e-30)),
             10 * std::log10(power(nz[0], size_t(skip), size_t(n)) / power(yi, size_t(skip), size_t(n))), bf->mean_wng_db()};
  std::printf("[bf] %-12s %-22s target SDR %.1f dB  noise suppression %.1f dB  WNG %.2f dB\n", type.c_str(),
              params.c_str(), r.sdr, r.sup, r.wng);
  return r;
}
}  // namespace

// Point interferer: steered methods must be distortionless; noise-statistics MVDR must null the interferer.
TEST(Bf, MvdrFamilyPointInterferer) {
  const int fs = 16000, n = fs * 6, hop = 160, M = 6;
  ArrayGeometry geom;
  geom.mic_xyz_m = uca(M, 0.0463f);
  Sig s = speechlike(n, fs, 11);
  for (int i = 0; i < 2 * fs; ++i) s[size_t(i)] = 0.f;   // first 2 s noise only (SPP initialisation / R_n)
  Sig v = white(n, 0.05f, 12);
  Multi tgt = plane_wave(s, geom.mic_xyz_m, 30.f, fs), itf = plane_wave(v, geom.mic_xyz_m, -100.f, fs);
  const int skip = 3 * fs;
  const BfResult das = run_bf_case("das", "", geom, tgt, itf, fs, hop, skip);
  for (auto nc : {"oracle", "spp"}) {
    const BfResult mv = run_bf_case("mvdr", std::string("loading=0.01,noise_cov=") + nc, geom, tgt, itf, fs, hop, skip);
    EXPECT_GT(mv.sdr, 20.0) << nc;
    EXPECT_GT(mv.sup, das.sup + 10.0) << nc;
    const BfResult so = run_bf_case("mvdr_souden", std::string("loading=0.01,noise_cov=") + nc, geom, tgt, itf, fs, hop, skip);
    EXPECT_GT(so.sdr, 10.0) << nc;      // Souden: noise residue in Phi_x = R_y - R_n limits suppression
    EXPECT_GT(so.sup, das.sup - 3.0) << nc;
    const BfResult rt = run_bf_case("mvdr_rtf", std::string("loading=0.01,noise_cov=") + nc, geom, tgt, itf, fs, hop, skip);
    EXPECT_GT(rt.sdr, 15.0) << nc;      // covariance-estimated RTF: small target distortion is expected
    // oracle R_n: full null on the interferer. SPP: target leakage into R_n biases the GEVD RTF -> smaller margin
    EXPECT_GT(rt.sup, das.sup + (std::string(nc) == "oracle" ? 10.0 : 4.0)) << nc;
    // GEV + BAN: same eigenvector as mvdr_rtf, per-bin BAN gain instead of distortionless scaling. Free field
    // (|h_m| = 1): the BAN gain is ~1, so GEV ~ mvdr_rtf here.
    const BfResult gv = run_bf_case("gev", std::string("loading=0.01,noise_cov=") + nc, geom, tgt, itf, fs, hop, skip);
    EXPECT_GT(gv.sdr, 10.0) << nc;
    EXPECT_NEAR(gv.sup, rt.sup, 2.0) << nc;
  }
  const BfResult sd = run_bf_case("sd", "", geom, tgt, itf, fs, hop, skip);
  EXPECT_GT(sd.sdr, 20.0);
  EXPECT_GE(sd.wng, -10.0 - 0.5);
}

// Approximately diffuse noise (64 independent plane waves over the sphere): superdirective beats DAS.
TEST(Bf, SuperdirectiveDiffuse) {
  const int fs = 16000, n = fs * 4, hop = 160, M = 6;
  ArrayGeometry geom;
  geom.mic_xyz_m = uca(M, 0.0463f);
  Multi tgt = plane_wave(speechlike(n, fs, 31), geom.mic_xyz_m, 30.f, fs);
  Multi nz(static_cast<size_t>(M), Sig(static_cast<size_t>(n), 0.f));
  const int D = 64;
  for (int k = 0; k < D; ++k) {   // Fibonacci sphere directions
    const float z = 1.f - 2.f * (k + 0.5f) / D, az = std::fmod(k * 137.50776f, 360.f);
    Multi w = plane_wave3(white(n, 0.02f, 100 + k), geom.mic_xyz_m, az, std::asin(z) * 180.f / kPi, fs);
    for (int m = 0; m < M; ++m)
      for (int i = 0; i < n; ++i) nz[size_t(m)][size_t(i)] += w[size_t(m)][size_t(i)];
  }
  const BfResult das = run_bf_case("das", "", geom, tgt, nz, fs, hop, fs);
  const BfResult sd = run_bf_case("sd", "", geom, tgt, nz, fs, hop, fs);
  const BfResult sd0 = run_bf_case("sd", "sd_mu=1e-5,wng_min_db=-30", geom, tgt, nz, fs, hop, fs);
  EXPECT_GT(sd.sdr, 20.0);
  EXPECT_GT(sd.sup, das.sup + 1.0);
  EXPECT_GE(sd.wng, -10.5);
  EXPECT_LT(sd0.wng, sd.wng);           // relaxing the WNG floor buys directivity with less robustness
  EXPECT_GT(sd0.sup, sd.sup - 0.5);
}

// ---------------------------------------------------------------- AEC (M=6, R=1, M->M)

namespace {
struct AecScene { Multi mic, near; Sig ref; int n; };

AecScene aec_scene(int fs, int M, bool dt, int only_mic = -1) {
  const int n = fs * 10;
  AecScene sc;
  sc.n = n;
  sc.ref = speechlike(n, fs, 21, 210.f);
  Sig near = speechlike(n, fs, 22, 120.f);
  for (int i = 0; i < n; ++i) near[size_t(i)] *= (dt && i > n / 2) ? 1.f : 0.f;
  std::mt19937 g(7);
  std::normal_distribution<float> d(0.f, 1.f);
  const int L = fs / 20;   // 50 ms echo path
  for (int m = 0; m < M; ++m) {
    Sig h(static_cast<size_t>(L));
    const int d0 = 20 + 3 * m;
    for (int k = d0; k < L; ++k) h[size_t(k)] = 0.05f * d(g) * std::exp(-float(k - d0) / (0.006f * fs));
    Sig e(static_cast<size_t>(n), 0.f);
    if (only_mic < 0 || only_mic == m)
      for (int i = 0; i < n; ++i)
        for (int k = d0; k < L && k <= i; ++k) e[size_t(i)] += h[size_t(k)] * sc.ref[size_t(i - k)];
    Sig w = white(n, 1e-3f, 40 + unsigned(m));
    Sig x(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) x[size_t(i)] = e[size_t(i)] + near[size_t(i)] + w[size_t(i)];
    sc.mic.push_back(x);
    sc.near.push_back(near);
  }
  return sc;
}

Multi run_aec(Aec& aec, AecScene sc, int fs, int M) {
  const int L = aec.latency_samples();
  StreamInfo si{fs, fs / 100, M, 1, nullptr};
  (void)si;
  const int B = aec.block_samples();
  FrameCtx ctx;
  Multi ref{sc.ref};
  std::vector<float> t1, t2;
  blocks(sc.n, B, [&](int s) {
    aec.push_render(view_of(ref, s, B, t1));
    AudioView io = view_of(sc.mic, s, B, t2);
    aec.process_capture(io, ctx);
    for (int m = 0; m < M; ++m) std::copy(io.ch(m), io.ch(m) + B, sc.mic[size_t(m)].begin() + s);
  });
  if (L > 0)   // compensate the declared module latency (as the runner does)
    for (auto& ch : sc.mic) { std::copy(ch.begin() + L, ch.end(), ch.begin()); std::fill(ch.end() - L, ch.end(), 0.f); }
  return sc.mic;
}
}  // namespace

class AecTest : public ::testing::TestWithParam<const char*> {};

TEST_P(AecTest, M6R1_ErleNoCrosstalkDoubleTalkReset) {
  const std::string type = GetParam();
  const int fs = 16000, M = 6;
  const std::string params = "filter_ms=100";
  auto mk = [&]() {
    auto a = make_aec(type);
    a->prepare(StreamInfo{fs, fs / 100, M, 1, nullptr}, Params::parse(params));
    return a;
  };
  // 1. far-end single talk: ERLE per mic after convergence (last 5 s)
  {
    auto a = mk();
    AecScene sc = aec_scene(fs, M, false);
    Multi y = run_aec(*a, sc, fs, M);
    for (int m = 0; m < M; ++m) {
      const double erle = 10 * std::log10(power(sc.mic[size_t(m)], size_t(5 * fs), size_t(sc.n)) / power(y[size_t(m)], size_t(5 * fs), size_t(sc.n)));
      std::printf("[aec] %-12s far-end ST  mic%d ERLE = %.1f dB\n", type.c_str(), m, erle);
      EXPECT_GT(erle, 15.0) << type << " mic " << m;
    }
    std::printf("[aec] %-12s stats: %s\n", type.c_str(), a->stats_json().c_str());
  }
  // 2. echo on mic 2 only: other mics must pass through (no cross-mic coupling of the filters)
  {
    auto a = mk();
    AecScene sc = aec_scene(fs, M, false, 2);
    Multi y = run_aec(*a, sc, fs, M);
    for (int m = 0; m < M; ++m) {
      if (m == 2) continue;
      double e = 0, p = 0;
      for (int i = fs; i < sc.n; ++i) {
        const double d = y[size_t(m)][size_t(i)] - sc.mic[size_t(m)][size_t(i)];
        e += d * d;
        p += double(sc.mic[size_t(m)][size_t(i)]) * sc.mic[size_t(m)][size_t(i)];
      }
      // mics without echo carry only 1e-3 white noise; AEC must not inject far-end into them
      const double leak_db = 10 * std::log10((e + 1e-30) / (p + 1e-30));
      EXPECT_LT(leak_db, type == "webrtc_aec3" ? 3.0 : -6.0) << type << " mic " << m;
    }
  }
  // 3. double talk in the second half: near-end preserved (SDR vs near truth on mic 0)
  {
    auto a = mk();
    AecScene sc = aec_scene(fs, M, true);
    Multi y = run_aec(*a, sc, fs, M);
    double e = 0, p = 0;
    for (int i = int(0.6 * sc.n); i < sc.n; ++i) {
      const double d = y[0][size_t(i)] - sc.near[0][size_t(i)];
      e += d * d;
      p += double(sc.near[0][size_t(i)]) * sc.near[0][size_t(i)];
    }
    const double sdr = 10 * std::log10(p / (e + 1e-30));
    std::printf("[aec] %-12s double talk near-end SDR (mic0) = %.1f dB\n", type.c_str(), sdr);
    // sanity floors only (library behaviour, not a benchmark): AEC3's nonlinear suppressor attenuates the
    // near end during double talk; SpeexDSP MDF shares step control across mics and adapts partly in DT.
    const double floor_db = type == "webrtc_aec3" ? -6.0 : type == "speex_mdf" ? 2.0 : type == "nlms" ? 0.0 : 10.0;
    EXPECT_GT(sdr, floor_db) << type;
    if (type == "nlms") {   // plain NLMS has no double-talk control: the Geigel DTD must recover the near end
      auto g = make_aec(type);
      g->prepare(StreamInfo{fs, fs / 100, M, 1, nullptr}, Params::parse(params + ",geigel_t=0.5"));
      Multi yg = run_aec(*g, sc, fs, M);
      double eg = 0;
      for (int i = int(0.6 * sc.n); i < sc.n; ++i) {
        const double d = yg[0][size_t(i)] - sc.near[0][size_t(i)];
        eg += d * d;
      }
      const double sdr_g = 10 * std::log10(p / (eg + 1e-30));
      std::printf("[aec] nlms+geigel  double talk near-end SDR (mic0) = %.1f dB  stats: %s\n", sdr_g, g->stats_json().c_str());
      EXPECT_GT(sdr_g, 10.0);
    }
  }
  // 4. reset() == fresh instance (bit-exact for our kernel, same for rebuilt library instances)
  {
    auto a = mk(), b = mk();
    AecScene sc = aec_scene(fs, M, true);
    run_aec(*a, sc, fs, M);
    a->reset();
    Multi ya = run_aec(*a, sc, fs, M), yb = run_aec(*b, sc, fs, M);
    double md = 0;
    for (int m = 0; m < M; ++m)
      for (int i = 0; i < sc.n; ++i) md = std::max(md, double(std::abs(ya[size_t(m)][size_t(i)] - yb[size_t(m)][size_t(i)])));
    EXPECT_LT(md, 1e-6) << type << " reset differs from fresh state";
  }
}

#ifdef MAPOC_WITH_WEBRTC
TEST(AecLatency, Aec3DeclaredLatencyMatchesMeasured) {
  for (int fs : {16000, 48000}) {
    auto a = make_aec("webrtc_aec3");
    a->prepare(StreamInfo{fs, fs / 100, 1, 1, nullptr}, Params::parse(""));
    const int n = fs * 6, B = a->block_samples();
    Sig s = white(n, 0.05f, 77), r = white(n, 1e-4f, 78), y(static_cast<size_t>(n));
    FrameCtx ctx;
    blocks(n, B, [&](int st) {
      AudioView rv{r.data() + st, 1, B, B};
      a->push_render(rv);
      std::copy(s.begin() + st, s.begin() + st + B, y.begin() + st);
      AudioView io{y.data() + st, 1, B, B};
      a->process_capture(io, ctx);
    });
    Sig tail(s.begin() + fs, s.end()), ytail(y.begin() + fs, y.end());
    const int lag = best_lag(tail, ytail, 1000);
    std::printf("[aec3] fs=%d measured capture lag=%d declared=%d\n", fs, lag, a->latency_samples());
    EXPECT_NEAR(lag, a->latency_samples(), 2);
  }
}
#endif

INSTANTIATE_TEST_SUITE_P(Baseline, AecTest,
                         ::testing::Values("pbfdaf_vss", "nlms"
#ifdef MAPOC_WITH_SPEEX
                                           , "speex_mdf"
#endif
#ifdef MAPOC_WITH_WEBRTC
                                           , "webrtc_aec3"
#endif
                                           ));

// ---------------------------------------------------------------- training-free commercial hybrids
// (classical NS stand in for the neural models, so no model files are needed)

TEST(CommercialHybrid, ResampleWrapperRunsA48kNsInside16k) {
  // omlsa_rs: OM-LSA at 48 kHz inside a 16 kHz stream; latency (2 G + L_inner) / 3 = (192 + 480) / 3 = 224
  auto ns = make_ns("omlsa_rs");
  ns->prepare(StreamInfo{16000, 160, 1, 0, nullptr}, Params{});
  EXPECT_EQ(ns->block_samples(), 160);
  EXPECT_EQ(ns->latency_samples(), 224);
  const int fs = 16000, n = fs * 2;
  Sig x = speechlike(n, fs, 3), y(size_t(n), 0.f);
  FrameCtx ctx;
  blocks(n, 160, [&](int st) {
    std::vector<float> b(x.begin() + st, x.begin() + st + 160);
    AudioView v{b.data(), 1, 160, 160};
    ns->process(v, ctx);
    std::copy(b.begin(), b.end(), y.begin() + st);
  });
  EXPECT_EQ(best_lag(x, y, 600), 224);
  // the rate change alone (identity_rs: up, down, nothing in between) is a pure delay of 2 G / 3 = 64 samples for
  // content below 0.47 fs: error < -40 dB on a harmonic signal up to 6.5 kHz
  auto id = make_ns("identity_rs");
  id->prepare(StreamInfo{16000, 160, 1, 0, nullptr}, Params{});
  EXPECT_EQ(id->latency_samples(), 64);
  Sig h(size_t(n), 0.f), z(size_t(n), 0.f);
  for (int i = 0; i < n; ++i)
    for (int k = 1; k * 150 < 6500; ++k) h[size_t(i)] += 0.02f * std::sin(2 * kPi * 150.f * k * i / fs + 0.3f * k);
  blocks(n, 160, [&](int st) {
    std::vector<float> b(h.begin() + st, h.begin() + st + 160);
    AudioView v{b.data(), 1, 160, 160};
    id->process(v, ctx);
    std::copy(b.begin(), b.end(), z.begin() + st);
  });
  double err = 0, ref = 0;
  for (int i = fs / 2; i < n; ++i) { const double d = z[size_t(i)] - h[size_t(i - 64)]; err += d * d; ref += double(h[size_t(i - 64)]) * h[size_t(i - 64)]; }
  EXPECT_LT(10 * std::log10(err / ref), -40.0);
  EXPECT_THROW(make_ns("omlsa_rs")->prepare(StreamInfo{44100, 441, 1, 0, nullptr}, Params{}), std::invalid_argument);
}

namespace {
// 1 x 1 echo scene: far end white-ish speech, echo = 0.5 * x delayed 20 samples + 10 % cubic distortion (residual a
// linear filter cannot remove), near end optional from t_near on. Returns ERLE over echo-only and the near-end gain
// in double talk, for the cascade with the given params (output shifted back by the module latency).
std::pair<double, double> cascade_echo(const std::string& params) {
  const int fs = 16000, hop = 160, n = fs * 8, t_near = fs * 6;
  Sig far = speechlike(n, fs, 41, 180.f), near = speechlike(n, fs, 42, 120.f);
  Sig echo(size_t(n), 0.f), mic(size_t(n), 0.f);
  for (int i = 20; i < n; ++i) {
    const float e = 0.5f * far[size_t(i - 20)];
    echo[size_t(i)] = e + 2.f * e * e * e;
  }
  for (int i = 0; i < n; ++i) mic[size_t(i)] = echo[size_t(i)] + (i >= t_near ? near[size_t(i)] : 0.f);
  auto aec = make_aec("cascade");
  aec->prepare(StreamInfo{fs, hop, 1, 1, nullptr}, Params::parse(params));
  const int B = aec->block_samples(), L = aec->latency_samples();
  Sig out(size_t(n), 0.f);
  FrameCtx ctx;
  for (int st = 0; st + B <= n; st += B) {
    std::vector<float> r(far.begin() + st, far.begin() + st + B), c(mic.begin() + st, mic.begin() + st + B);
    aec->push_render(AudioView{r.data(), 1, B, B});
    AudioView io{c.data(), 1, B, B};
    aec->process_capture(io, ctx);
    std::copy(c.begin(), c.end(), out.begin() + st);
  }
  Sig o(size_t(n), 0.f);
  for (int i = 0; i + L < n; ++i) o[size_t(i)] = out[size_t(i + L)];
  const double erle = 10 * std::log10(power(mic, size_t(3 * fs), size_t(t_near)) / power(o, size_t(3 * fs), size_t(t_near)));
  // near-end gain in double talk: projection of the output on the near-end signal
  double sn = 0, nn = 0;
  for (int i = t_near; i < n - L; ++i) { sn += double(o[size_t(i)]) * near[size_t(i)]; nn += double(near[size_t(i)]) * near[size_t(i)]; }
  return {erle, 20 * std::log10(std::max(1e-9, sn / nn))};
}
}  // namespace

TEST(CommercialHybrid, ClassicalResPostFilterAddsErleKeepsNearEnd) {
  const auto lin = cascade_echo("res=none");
  const auto pf = cascade_echo("res=pf");
  EXPECT_GT(pf.first, lin.first + 6.0) << "linear " << lin.first << " dB, + pf " << pf.first << " dB";
  EXPECT_GT(pf.second, -3.0) << "near-end gain in double talk " << pf.second << " dB";
  // pf needs the echo estimate of a linear-subtractive stage
  EXPECT_THROW(make_aec("cascade")->prepare(StreamInfo{16000, 160, 1, 1, nullptr}, Params::parse("linear=speex_mdf,res=pf")),
               std::invalid_argument);
  auto pfa = make_aec("pf");
  pfa->prepare(StreamInfo{16000, 160, 1, 1, nullptr}, Params{});
  std::vector<float> b(160, 0.f);
  FrameCtx ctx;
  EXPECT_THROW(pfa->process_capture(AudioView{b.data(), 1, 160, 160}, ctx), std::logic_error);   // no echo estimate
}

TEST(CommercialHybrid, CascadePostNsAndNsAsRes) {
  // post NS latency adds to the RES latency; nsres_<ns> is the NS with the Aec interface
  auto a = make_aec("cascade");
  a->prepare(StreamInfo{16000, 160, 1, 1, nullptr}, Params::parse("res=pf,post=omlsa"));
  EXPECT_EQ(a->latency_samples(), 160 + 160);
  auto r = make_aec("nsres_omlsa");
  r->prepare(StreamInfo{16000, 160, 1, 1, nullptr}, Params{});
  EXPECT_EQ(r->latency_samples(), 160);
  EXPECT_FALSE(r->needs_echo_estimate());
}

TEST(CommercialHybrid, MaskWeightedSrpFindsTheTalkerInDirectionalNoise) {
  // speech-like talker at 50 deg plus a stationary white noise source at -120 deg (-6 dB broadband, but it dominates
  // most bins between and above the harmonics): plain SRP-PHAT locks onto the noise; the NS mask (OM-LSA here; its
  // -18 dB gain floor makes it a weak mask compared with a neural NS) weights the speech-dominated bins
  const int fs = 16000, n = fs * 4, hop = 160;
  ArrayGeometry geom;
  geom.mic_xyz_m = uca(6, 0.0463f);
  Sig s = speechlike(n, fs, 61), v = white(n, 0.05f, 62);
  Multi xs = plane_wave(s, geom.mic_xyz_m, 50.f, fs), xv = plane_wave(v, geom.mic_xyz_m, -120.f, fs), x = xs;
  const double gain = 0.5 * std::sqrt(power(s) / power(v));   // noise 6 dB below the talker (broadband)
  for (size_t m = 0; m < x.size(); ++m)
    for (int i = 0; i < n; ++i) x[m][size_t(i)] += float(gain) * xv[m][size_t(i)];
  auto run = [&](const char* type, const char* params) {
    auto doa = make_doa(type);
    doa->prepare(StreamInfo{fs, hop, 6, 0, &geom}, Params::parse(params));
    FrameCtx ctx;
    std::vector<float> tmp;
    int good = 0, tot = 0;
    blocks(n, hop, [&](int st) {
      ctx.doa.clear();
      doa->process(view_of(x, st, hop, tmp), ctx);
      if (!ctx.doa.empty() && st > fs) { ++tot; good += az_err(ctx.doa[0].az_deg, 50.f) < 10.f; }
    });
    return tot ? double(good) / tot : 0.0;
  };
  const double plain = run("srp_phat", "track=0,gate_db=0,f_hi_hz=6000");
  const double masked = run("srp_phat_mask", "track=0,gate_db=0,f_hi_hz=6000,mask_ns=omlsa");
  EXPECT_GT(masked, plain + 0.3) << "acc@10 plain " << plain << ", masked " << masked;
}
