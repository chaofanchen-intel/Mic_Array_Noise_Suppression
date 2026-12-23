// Rate wrapper for 48 kHz-only NS models: type "<inner>_rs" (e.g. dfn3_rs, rnnoise_rs) runs <inner> at 48 kHz inside a
// stream at fs = 48000 / R for an integer R (16 kHz -> R = 3, 24 kHz -> R = 2; R = 1 is a plain pass-through to the
// inner model). Commercial use follows the inner model (dfn3: MIT OR Apache-2.0); the resampler is our own code.
//   up   : zero-stuffing by R, then the low-pass h (gain R), at 48 kHz
//   down : the same low-pass h, then every R-th sample
// h: linear-phase windowed sinc (Kaiser beta 8), 2 G + 1 taps at 48 kHz, cutoff 0.47 * fs (0.94 x the low-rate
// Nyquist; about 1.2 kHz transition), G = 96. Each filter delays by G samples at 48 kHz; G and the inner latency are
// multiples of R, so the whole module shifts by an integer number of low-rate samples:
//   latency = (2 G + L_inner) / R   (dfn3: (192 + 1440) / 3 = 544 samples = 34 ms at 16 kHz; 34 ms at 24 kHz)
// Block: inner native block / R (dfn3: 480 / 3 = 160 = 10 ms at 16 kHz). Params are passed to the inner model.
// Content above 0.47 fs is removed (the low-rate signal has none above fs/2 anyway); passband ripple < 0.01 dB.
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/module.h"

namespace mapoc {

namespace {

double bessel_i0(double x) {
  double s = 1.0, t = 1.0;
  for (int k = 1; k < 50; ++k) {
    t *= (x / (2.0 * k)) * (x / (2.0 * k));
    s += t;
    if (t < 1e-12 * s) break;
  }
  return s;
}

}  // namespace

class ResampleNs : public NoiseSuppressor {
 public:
  ResampleNs(std::string type, std::unique_ptr<NoiseSuppressor> inner, std::string inner_type)
      : type_(std::move(type)), inner_type_(std::move(inner_type)), inner_(std::move(inner)) {}
  std::string name() const override { return type_; }
  void prepare(const StreamInfo& s, const Params& p) override {
    constexpr int kFs = 48000, kG = 96;
    if (s.fs <= 0 || kFs % s.fs != 0) throw std::invalid_argument(type_ + ": fs must divide 48000 (16 / 24 / 48 kHz)");
    R_ = kFs / s.fs;
    C_ = std::max(1, s.num_mics);
    StreamInfo si = s;
    si.fs = kFs;
    si.hop = s.hop * R_;
    inner_->prepare(si, p);
    const int Bi = inner_->block_samples() > 0 ? inner_->block_samples() : si.hop;
    if (Bi % R_) throw std::invalid_argument(type_ + ": inner block not a multiple of the rate factor");
    Bi_ = Bi;
    B_ = Bi / R_;
    const int Li = inner_->latency_samples();
    if (R_ > 1 && ((2 * kG + Li) % R_)) throw std::invalid_argument(type_ + ": latency is not an integer at this rate");
    latency_ = R_ == 1 ? Li : (2 * kG + Li) / R_;
    if (R_ > 1) {
      const int N = 2 * kG + 1;
      const double fc = 0.47 / R_;   // cycles per 48 kHz sample
      const double beta = 8.0, i0b = bessel_i0(beta);
      h_.assign(size_t(N), 0.f);
      for (int n = 0; n < N; ++n) {
        const double t = n - kG, r = t / kG;
        const double sinc = t == 0 ? 2.0 * fc : std::sin(2.0 * M_PI * fc * t) / (M_PI * t);
        h_[size_t(n)] = float(sinc * bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / i0b);
      }
      double sum = 0;
      for (float v : h_) sum += v;
      for (float& v : h_) v = float(v / sum);   // unit DC gain
    }
    hi_.assign(size_t(C_) * Bi_, 0.f);
    reset();
  }
  void reset() override {
    inner_->reset();
    const size_t N = h_.size();   // buffers: [N - 1 history | Bi new samples] at 48 kHz
    up_hist_.assign(size_t(C_), std::vector<float>(N + size_t(Bi_), 0.f));
    dn_hist_.assign(size_t(C_), std::vector<float>(N + size_t(Bi_), 0.f));
  }
  int block_samples() const override { return B_; }
  int latency_samples() const override { return latency_; }
  std::string stats_json() const override {
    return "\"inner\":\"" + inner_type_ + "\",\"rate_factor\":" + std::to_string(R_) + "," + inner_->stats_json();
  }
  void process(AudioView io, FrameCtx& ctx) override {
    if (R_ == 1) { inner_->process(io, ctx); return; }
    const int N = int(h_.size()), H = N - 1;
    auto fir = [&](std::vector<float>& buf, int n) {   // output for new sample n (buf[H + n] is the newest)
      double acc = 0;
      const float* xb = buf.data() + n + H;
      for (int k = 0; k < N; ++k) acc += double(h_[size_t(k)]) * xb[-k];
      return float(acc);
    };
    for (int c = 0; c < io.channels; ++c) {   // up: zero-stuff by R into the buffer, then filter
      auto& hx = up_hist_[size_t(c)];
      const float* x = io.ch(c);
      float* y = hi_.data() + size_t(c) * Bi_;
      for (int n = 0; n < Bi_; ++n) hx[size_t(H + n)] = n % R_ == 0 ? float(R_) * x[n / R_] : 0.f;
      for (int n = 0; n < Bi_; ++n) y[n] = fir(hx, n);
      std::copy(hx.begin() + Bi_, hx.begin() + Bi_ + H, hx.begin());
    }
    AudioView hv{hi_.data(), io.channels, Bi_, Bi_};
    inner_->process(hv, ctx);
    for (int c = 0; c < io.channels; ++c) {   // down: filter, keep every R-th sample
      auto& hz = dn_hist_[size_t(c)];
      const float* v = hi_.data() + size_t(c) * Bi_;
      float* z = io.ch(c);
      std::copy(v, v + Bi_, hz.begin() + H);
      for (int n = 0; n < Bi_; n += R_) z[n / R_] = fir(hz, n);
      std::copy(hz.begin() + Bi_, hz.begin() + Bi_ + H, hz.begin());
    }
  }

 private:
  std::string type_, inner_type_;
  std::unique_ptr<NoiseSuppressor> inner_;
  int R_ = 1, C_ = 1, B_ = 0, Bi_ = 0, latency_ = 0;
  std::vector<float> h_, hi_;
  std::vector<std::vector<float>> up_hist_, dn_hist_;
};

// "identity": pass-through NS (latency 0, any block) -- isolates the rate wrapper in tests (identity_rs) and is a
// no-op stage for ablations
class IdentityNs : public NoiseSuppressor {
 public:
  std::string name() const override { return "identity"; }
  void prepare(const StreamInfo&, const Params&) override {}
  void reset() override {}
  int block_samples() const override { return 0; }
  int latency_samples() const override { return 0; }
  void process(AudioView, FrameCtx&) override {}
};
std::unique_ptr<NoiseSuppressor> make_identity_ns() { return std::make_unique<IdentityNs>(); }

// "<inner>_rs" -> rate wrapper around make_ns(<inner>) (the inner model must run at 48 kHz)
std::unique_ptr<NoiseSuppressor> make_resample_ns(const std::string& type) {
  if (type.size() <= 3 || type.compare(type.size() - 3, 3, "_rs") != 0) return nullptr;
  const std::string inner = type.substr(0, type.size() - 3);
  return std::make_unique<ResampleNs>(type, make_ns(inner), inner);
}

}  // namespace mapoc
