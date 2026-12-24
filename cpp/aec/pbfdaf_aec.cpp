// Host wrapper: Aec interface -> portable kernel (kernels/aec_pbfdaf.h). Architecture v2 §13.3.
// Params: filter_ms, mu, delta, avg_tau_s, two_path (default: on for pbfdaf_vss, off for the fixed-mu smoke twin),
//         aumdf (0 = fully constrained MDF, 1 = SpeexDSP's alternately constrained update; see aec_pbfdaf.h).
// mu, delta and avg_tau_s only act in the fixed-step mode (pbfdaf); pbfdaf_vss computes its own per-bin step.
#include <cstddef>
#include <memory>
#include <vector>

#include "core/module.h"
#include "kernels/aec_pbfdaf.h"

namespace mapoc {

class PbfdafAec : public Aec {
 public:
  explicit PbfdafAec(int vss) : vss_(vss) {}
  std::string name() const override { return vss_ ? "pbfdaf_vss" : "pbfdaf"; }
  void prepare(const StreamInfo& s, const Params& p) override {
    if (s.num_refs < 1) throw std::invalid_argument("pbfdaf: needs R >= 1 reference channels");
    cfg_ = pbfdaf_cfg{s.fs, s.hop, s.num_mics, s.num_refs, float(p.num("filter_ms", 200)), float(p.num("mu", 0.6)),
                      float(p.num("delta", 0.3)), float(p.num("avg_tau_s", 1.0) * 1000.0), vss_,
                      int(p.num("two_path", vss_)), int(p.num("aumdf", 0))};
    const size_t sz = pbfdaf_mem_size(&cfg_);
    if (!sz) throw std::invalid_argument("pbfdaf: invalid configuration");
    mem_.assign(sz, std::byte{0});
    if (pbfdaf_init(mem_.data(), sz, &cfg_, &st_) != PBFDAF_OK) throw std::runtime_error("pbfdaf_init failed");
    ptrs_.resize(size_t(std::max(s.num_mics, s.num_refs)));
    cptrs_.resize(size_t(s.num_refs));
  }
  void reset() override { pbfdaf_reset(st_); }
  int block_samples() const override { return cfg_.block; }
  int latency_samples() const override { return 0; }
  bool linear_subtractive() const override { return true; }
  size_t memory_bytes() const { return mem_.size(); }
  std::string stats_json() const override {
    return "\"kernel_bytes\":" + std::to_string(mem_.size()) + ",\"partitions\":" + std::to_string(pbfdaf_partitions(st_)) +
           ",\"per_mic_resets\":" + std::to_string(pbfdaf_resets(st_)) + ",\"two_path\":" + std::to_string(cfg_.two_path) + ",\"aumdf\":" + std::to_string(cfg_.aumdf) +
           ",\"fg_updates\":" + std::to_string(pbfdaf_fg_updates(st_)) + ",\"bg_resets\":" + std::to_string(pbfdaf_bg_resets(st_));
  }

  void push_render(const AudioView& ref) override {
    for (int r = 0; r < ref.channels; ++r) cptrs_[size_t(r)] = ref.ch(r);
    pbfdaf_push_render(st_, cptrs_.data());
  }
  void process_capture(AudioView mic, FrameCtx& ctx) override {
    for (int m = 0; m < mic.channels; ++m) ptrs_[size_t(m)] = mic.ch(m);
    const int dt = ctx.ref_valid ? ctx.double_talk : 1;  // freeze on unknown/invalid reference
    if (pbfdaf_process_capture(st_, ptrs_.data(), dt) == PBFDAF_REF_UNDERRUN) ctx.ref_valid = false;
  }

 private:
  int vss_ = 0;
  pbfdaf_cfg cfg_{};
  std::vector<std::byte> mem_;
  pbfdaf* st_ = nullptr;
  std::vector<float*> ptrs_;
  std::vector<const float*> cptrs_;
};

std::unique_ptr<Aec> make_pbfdaf_aec(bool vss) { return std::make_unique<PbfdafAec>(vss ? 1 : 0); }

}  // namespace mapoc
