// Host wrapper: Aec interface -> kernels/aec_nlms.h (time-domain NLMS, M x R filters, M -> M).
// Params: filter_ms (128), mu (0.5), delta (0.1), geigel_t (0 = no DTD), hangover_ms (60).
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/module.h"
#include "kernels/aec_nlms.h"

namespace mapoc {

class NlmsAec : public Aec {
 public:
  std::string name() const override { return "nlms"; }
  void prepare(const StreamInfo& s, const Params& p) override {
    if (s.num_refs < 1) throw std::invalid_argument("nlms: needs R >= 1 reference channels");
    nlms_default_cfg(&cfg_, s.fs, s.hop, s.num_mics, s.num_refs);
    cfg_.filter_ms = float(p.num("filter_ms", cfg_.filter_ms));
    cfg_.mu = float(p.num("mu", cfg_.mu));
    cfg_.delta = float(p.num("delta", cfg_.delta));
    cfg_.geigel_t = float(p.num("geigel_t", cfg_.geigel_t));
    cfg_.hangover_ms = float(p.num("hangover_ms", cfg_.hangover_ms));
    const size_t sz = nlms_mem_size(&cfg_);
    if (!sz) throw std::invalid_argument("nlms: invalid configuration");
    mem_.assign(sz, std::byte{0});
    st_ = nlms_init(mem_.data(), sz, &cfg_);
    if (!st_) throw std::runtime_error("nlms_init failed");
    ptrs_.resize(size_t(s.num_mics));
    cptrs_.resize(size_t(s.num_refs));
  }
  void reset() override { nlms_reset(st_); }
  int block_samples() const override { return cfg_.block; }
  int latency_samples() const override { return 0; }
  bool linear_subtractive() const override { return true; }
  std::string stats_json() const override {
    return "\"kernel_bytes\":" + std::to_string(mem_.size()) + ",\"taps\":" + std::to_string(nlms_taps(st_)) +
           ",\"per_mic_resets\":" + std::to_string(nlms_resets(st_)) +
           ",\"hold_fraction\":" + std::to_string(nlms_hold_fraction(st_));
  }
  void push_render(const AudioView& ref) override {
    for (int r = 0; r < ref.channels; ++r) cptrs_[size_t(r)] = ref.ch(r);
    nlms_push_render(st_, cptrs_.data());
  }
  void process_capture(AudioView mic, FrameCtx& ctx) override {
    for (int m = 0; m < mic.channels; ++m) ptrs_[size_t(m)] = mic.ch(m);
    const int dt = ctx.ref_valid ? ctx.double_talk : 1;
    if (nlms_process_capture(st_, ptrs_.data(), dt)) ctx.ref_valid = false;
  }

 private:
  nlms_cfg cfg_{};
  std::vector<std::byte> mem_;
  aec_nlms* st_ = nullptr;
  std::vector<float*> ptrs_;
  std::vector<const float*> cptrs_;
};

std::unique_ptr<Aec> make_nlms_aec() { return std::make_unique<NlmsAec>(); }

}  // namespace mapoc
