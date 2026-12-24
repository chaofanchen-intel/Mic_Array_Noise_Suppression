// Classical residual-echo suppressor as an Aec stage (type "pf"): kernels/res_pf.h, one instance per channel.
// It does not adapt to the far end itself; it needs the preceding linear AEC's echo estimate (set_echo_estimate),
// which the hosts provide: cascade_aec (yhat = mic - e of a linear-subtractive stage) and the pipeline's structure B
// (the per-mic estimates passed through the same beamformer weights, process_shadow). Own code, no weights.
// Params: leak_tau_s, leak_min, decay_10ms, over, dd, gmin_db (kernel defaults if absent). Latency: one hop; none in
// the spectral form (process_spectral, on a host's kstft spectra: fused structure B in the pipeline).
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/module.h"
#include "kernels/res_pf.h"

namespace mapoc {

class ResPfAec : public Aec {
 public:
  std::string name() const override { return "pf"; }
  void prepare(const StreamInfo& s, const Params& p) override {
    res_pf_cfg c;
    res_pf_default_cfg(&c, s.fs, s.hop);
    c.leak_tau_s = float(p.num("leak_tau_s", c.leak_tau_s));
    c.leak_min = float(p.num("leak_min", c.leak_min));
    c.decay_10ms = float(p.num("decay_10ms", c.decay_10ms));
    c.over = float(p.num("over", c.over));
    c.dd = float(p.num("dd", c.dd));
    c.gmin_db = float(p.num("gmin_db", c.gmin_db));
    cfg_ = c;
    const size_t sz = res_pf_mem_size(&c);
    if (!sz) throw std::invalid_argument("pf: invalid configuration");
    const int C = std::max(1, s.num_mics);
    mem_.assign(size_t(C), std::vector<std::byte>(sz));
    st_.assign(size_t(C), nullptr);
    for (int i = 0; i < C; ++i)
      if (!(st_[size_t(i)] = res_pf_init(mem_[size_t(i)].data(), sz, &c))) throw std::runtime_error("pf: init failed");
  }
  void reset() override { for (auto* s : st_) res_pf_reset(s); }
  int block_samples() const override { return 0; }
  int latency_samples() const override { return cfg_.hop; }
  bool needs_echo_estimate() const override { return true; }
  void set_echo_estimate(const AudioView* y) override { yhat_ = y; }
  std::string stats_json() const override {
    double leak = 0, g = 0;
    for (auto* s : st_) { leak += res_pf_leak(s); g += res_pf_mean_gain_db(s); }
    const double n = double(std::max<size_t>(1, st_.size()));
    return "\"leak_final\":" + std::to_string(leak / n) + ",\"mean_gain_db\":" + std::to_string(g / n) +
           ",\"over\":" + std::to_string(cfg_.over) + ",\"gmin_db\":" + std::to_string(cfg_.gmin_db) +
           ",\"weights_license\":\"none (own classical code)\"";
  }
  void push_render(const AudioView&) override {}
  void process_capture(AudioView mic, FrameCtx&) override {
    if (!yhat_ || yhat_->channels < mic.channels || yhat_->frames != mic.frames)
      throw std::logic_error("pf: echo estimate missing or misaligned (host must call set_echo_estimate)");
    if (mic.frames != cfg_.hop) throw std::logic_error("pf: block != prepared hop");
    for (int c = 0; c < mic.channels; ++c) res_pf_process(st_[size_t(c)], mic.ch(c), yhat_->ch(c), mic.ch(c));
  }
  bool supports_spectral() const override { return true; }
  void process_spectral(int c, float* X, const float* Yhat) override {
    res_pf_process_spec(st_[size_t(c)], reinterpret_cast<kcpx*>(X), reinterpret_cast<const kcpx*>(Yhat));
  }

 private:
  res_pf_cfg cfg_{};
  std::vector<std::vector<std::byte>> mem_;
  std::vector<res_pf*> st_;
  const AudioView* yhat_ = nullptr;
};

// An NS as a render-free "RES" (type "nsres_<ns type>"): the hybrid without a far-end input (e.g. nsres_dfn3_rs).
class NsResAec : public Aec {
 public:
  explicit NsResAec(std::string ns_type) : ns_type_(std::move(ns_type)), ns_(make_ns(ns_type_)) {}
  std::string name() const override { return "nsres_" + ns_type_; }
  void prepare(const StreamInfo& s, const Params& p) override {
    StreamInfo si = s;
    si.num_refs = 0;
    ns_->prepare(si, p);
  }
  void reset() override { ns_->reset(); }
  int block_samples() const override { return ns_->block_samples(); }
  int latency_samples() const override { return ns_->latency_samples(); }
  std::string stats_json() const override { return "\"ns\":\"" + ns_type_ + "\"," + ns_->stats_json(); }
  void push_render(const AudioView&) override {}
  void process_capture(AudioView mic, FrameCtx& ctx) override { ns_->process(mic, ctx); }

 private:
  std::string ns_type_;
  std::unique_ptr<NoiseSuppressor> ns_;
};

std::unique_ptr<Aec> make_res_pf_aec() { return std::make_unique<ResPfAec>(); }
std::unique_ptr<Aec> make_nsres_aec(const std::string& type) {
  if (type.rfind("nsres_", 0) != 0) return nullptr;
  return std::make_unique<NsResAec>(type.substr(6));
}

}  // namespace mapoc
