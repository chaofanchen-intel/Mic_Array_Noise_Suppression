// Host wrapper: DoaEstimator -> kernels/doa_gcc.h. Types: srp_phat | gcc_phat | srp_phat_mask | gcc_phat_mask.
// Writes one estimate into ctx.doa every `update_ms` (ctx.doa left empty on other blocks, and while the tracker
// has no track). Params: kernel fields by name (track=0, gate_db=0 -> the untracked per-update estimate).
// *_mask (NS/DoA hybrid, no training): a single-channel NS (mask_ns; default dfn3 at 48 kHz, dfn3_rs at 16 / 24 kHz,
// both MIT OR Apache-2.0) runs on the ref mic (ref_mic, default 0); p_k = min(1, |S^_k| / |X_ref,k|) in the kernel's
// STFT framing weights the pair spectra (doa_gcc_set_weights, mask_mode 1 | 2). As in mask-MVDR (cpp/bf/mvdr_bf.cpp)
// the mics are delayed by D = L_ns + B_ns - gcd(B_ns, hop) so that S^ is available: the direction estimate refers
// to audio D samples old (no audio output, so latency_samples stays 0). mask_threads / mask_device go to the NS.
#include <cmath>
#include <numeric>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/delay_line.h"
#include "core/module.h"
#include "kernels/doa_gcc.h"
#include "kernels/kstft.h"

namespace mapoc {

class GccDoa : public DoaEstimator {
 public:
  GccDoa(int method, bool mask) : method_(method), mask_(mask) {}
  std::string name() const override {
    return std::string(method_ == DOA_SRP_PHAT ? "srp_phat" : "gcc_phat") + (mask_ ? "_mask" : "");
  }
  void prepare(const StreamInfo& s, const Params& p) override {
    if (!s.geometry || int(s.geometry->mic_xyz_m.size()) != s.num_mics)
      throw std::invalid_argument(name() + ": needs array geometry for all M mics");
    if (s.num_mics > DOA_MAX_MICS) throw std::invalid_argument(name() + ": too many mics");
    doa_gcc_cfg c;
    doa_gcc_default_cfg(&c, s.fs, s.hop, s.num_mics, method_);
    for (int m = 0; m < s.num_mics; ++m)
      for (int a = 0; a < 3; ++a) c.mic_xyz[m][a] = s.geometry->mic_xyz_m[size_t(m)][size_t(a)];
    c.f_lo_hz = float(p.num("f_lo_hz", c.f_lo_hz));
    c.f_hi_hz = float(std::min(p.num("f_hi_hz", c.f_hi_hz), 0.5 * s.fs));
    c.avg_tau_s = float(p.num("avg_tau_s", c.avg_tau_s));
    c.update_frames = std::max(1, int(std::lround(p.num("update_ms", 100) * s.fs / 1000.0 / s.hop)));
    c.interp = int(p.num("interp", c.interp));
    c.az_step_deg = float(p.num("az_step_deg", c.az_step_deg));
    c.el_min_deg = float(p.num("el_min_deg", c.el_min_deg));
    c.el_max_deg = float(p.num("el_max_deg", c.el_max_deg));
    c.el_step_deg = float(p.num("el_step_deg", c.el_step_deg));
    c.gate_db = float(p.num("gate_db", c.gate_db));
    c.track = int(p.num("track", c.track));
    c.track_gate_deg = float(p.num("track_gate_deg", c.track_gate_deg));
    c.track_peak_ratio = float(p.num("track_peak_ratio", c.track_peak_ratio));
    c.track_smooth = float(p.num("track_smooth", c.track_smooth));
    c.track_confirm = int(p.num("track_confirm", c.track_confirm));
    c.track_hold = int(p.num("track_hold", c.track_hold));
    c.track_peaks = int(p.num("track_peaks", c.track_peaks));
    c.mask_mode = int(p.num("mask_mode", c.mask_mode));
    cfg_ = c;
    delay_ = 0;
    ns_.reset();
    if (mask_) {
      ref_ = int(p.num("ref_mic", 0));
      if (ref_ < 0 || ref_ >= s.num_mics) throw std::invalid_argument(name() + ": ref_mic out of range");
      mask_type_ = p.str("mask_ns", s.fs == 48000 ? "dfn3" : "dfn3_rs");
      ns_ = make_ns(mask_type_);
      Params np;
      np.kv["threads"] = p.str("mask_threads", "1");
      np.kv["device"] = p.str("mask_device", "CPU");
      ns_->prepare(StreamInfo{s.fs, s.hop, 1, 0, nullptr}, np);
      ns_block_ = ns_->block_samples() > 0 ? ns_->block_samples() : s.hop;
      const int L = ns_->latency_samples();
      delay_ = L + ns_block_ - std::gcd(ns_block_, s.hop);
      ns_pad_ = delay_ - L;
      ns_buf_.assign(size_t(ns_block_), 0.f);
      const size_t ksz = kstft_mem_size(s.hop);
      kmem_.assign(2, std::vector<std::byte>(ksz));
      for (int i = 0; i < 2; ++i) kst_[i] = kstft_init(s.hop, kmem_[size_t(i)].data(), ksz);
      S_.assign(size_t(s.hop + 1), kcpx{0, 0});
      X_.assign(size_t(s.hop + 1), kcpx{0, 0});
      w_.assign(size_t(s.hop + 1), 0.f);
      dly_.assign(size_t(s.num_mics) * s.hop, 0.f);
    }
    const size_t sz = doa_gcc_mem_size(&c);
    if (!sz) throw std::invalid_argument(name() + ": invalid configuration");
    mem_.assign(sz, std::byte{0});
    st_ = doa_gcc_init(mem_.data(), sz, &c);
    if (!st_) throw std::runtime_error(name() + ": init failed");
    ptr_.resize(size_t(s.num_mics));
    if (ns_) reset();
  }
  void reset() override {
    doa_gcc_reset(st_);
    if (ns_) {
      ns_->reset();
      for (auto* k : kst_) kstft_reset(k);
      dl_.assign(size_t(cfg_.num_mics), DelayLine{});
      for (auto& d : dl_) d.init(delay_);
      ns_in_.clear();
      ns_out_.assign(size_t(ns_pad_), 0.f);
      ns_in_.reserve(size_t(ns_block_ + cfg_.hop));   // no allocation in process()
      ns_out_.reserve(size_t(ns_pad_ + ns_block_ + cfg_.hop));
      wsum_ = 0;
      wn_ = 0;
    }
  }
  int block_samples() const override { return cfg_.hop; }
  int latency_samples() const override { return 0; }
  std::string stats_json() const override {
    std::string j = "\"kernel_bytes\":" + std::to_string(mem_.size());
    if (ns_)
      j += ",\"mask_ns\":\"" + mask_type_ + "\",\"mask_delay_samples\":" + std::to_string(delay_) + ",\"mask_mode\":" +
           std::to_string(cfg_.mask_mode) + ",\"mean_mask\":" + std::to_string(wn_ ? wsum_ / double(wn_) : 0.0) +
           ",\"mask_ns_stats\":{" + ns_->stats_json() + "}";
    return j;
  }
  void process(const AudioView& mic, FrameCtx& ctx) override {
    if (ns_) {
      masked_frame(mic);
    } else {
      for (int m = 0; m < mic.channels; ++m) ptr_[size_t(m)] = mic.ch(m);
    }
    doa_est e;
    if (doa_gcc_process(st_, ptr_.data(), &e) && e.valid) ctx.doa.push_back({e.az_deg, e.el_deg, e.conf});
  }

 private:
  // NS on the undelayed ref mic -> S^ (pre-padded by ns_pad_); mics delayed by delay_; weights from |S^| / |X_ref|
  void masked_frame(const AudioView& mic) {
    const int hop = cfg_.hop, K = hop + 1;
    const float* ref = mic.ch(ref_);
    ns_in_.insert(ns_in_.end(), ref, ref + hop);
    FrameCtx nctx;
    while (int(ns_in_.size()) >= ns_block_) {
      std::copy(ns_in_.begin(), ns_in_.begin() + ns_block_, ns_buf_.begin());
      ns_in_.erase(ns_in_.begin(), ns_in_.begin() + ns_block_);
      AudioView v{ns_buf_.data(), 1, ns_block_, ns_block_};
      ns_->process(v, nctx);
      ns_out_.insert(ns_out_.end(), ns_buf_.begin(), ns_buf_.end());
    }
    if (int(ns_out_.size()) < hop) throw std::logic_error(name() + ": NS output not available (delay too short)");
    for (int m = 0; m < mic.channels; ++m) {
      dl_[size_t(m)].process(mic.ch(m), dly_.data() + size_t(m) * hop, hop);
      ptr_[size_t(m)] = dly_.data() + size_t(m) * hop;
    }
    kstft_analyze(kst_[0], ns_out_.data(), S_.data());
    kstft_analyze(kst_[1], ptr_[size_t(ref_)], X_.data());
    ns_out_.erase(ns_out_.begin(), ns_out_.begin() + hop);
    double ws = 0;
    for (int k = 0; k < K; ++k) {
      const float s2 = S_[size_t(k)].r * S_[size_t(k)].r + S_[size_t(k)].i * S_[size_t(k)].i;
      const float x2 = X_[size_t(k)].r * X_[size_t(k)].r + X_[size_t(k)].i * X_[size_t(k)].i;
      w_[size_t(k)] = std::min(1.f, std::sqrt(s2 / (x2 + 1e-20f)));
      ws += w_[size_t(k)];
    }
    wsum_ += ws / K;
    ++wn_;
    doa_gcc_set_weights(st_, w_.data());
  }
  int method_;
  bool mask_ = false;
  std::unique_ptr<NoiseSuppressor> ns_;
  std::string mask_type_;
  int ref_ = 0, delay_ = 0, ns_block_ = 0, ns_pad_ = 0;
  std::vector<float> ns_in_, ns_out_, ns_buf_, w_, dly_;
  std::vector<DelayLine> dl_;
  std::vector<std::vector<std::byte>> kmem_;
  kstft* kst_[2] = {nullptr, nullptr};
  std::vector<kcpx> S_, X_;
  double wsum_ = 0;
  long wn_ = 0;
  doa_gcc_cfg cfg_{};
  std::vector<std::byte> mem_;
  doa_gcc* st_ = nullptr;
  std::vector<const float*> ptr_;
};

std::unique_ptr<DoaEstimator> make_gcc_doa(const std::string& type) {
  if (type == "srp_phat") return std::make_unique<GccDoa>(DOA_SRP_PHAT, false);
  if (type == "gcc_phat") return std::make_unique<GccDoa>(DOA_GCC_PHAT, false);
  if (type == "srp_phat_mask") return std::make_unique<GccDoa>(DOA_SRP_PHAT, true);
  if (type == "gcc_phat_mask") return std::make_unique<GccDoa>(DOA_GCC_PHAT, true);
  return nullptr;
}

}  // namespace mapoc
