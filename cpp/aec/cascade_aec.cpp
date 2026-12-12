// AEC cascade: linear AEC followed by a residual-echo suppressor (RES), both through the Aec interface.
//   capture -> linear (e.g. pbfdaf_vss, M -> M, latency 0) -> RES (e.g. dtln_aec / ms_aec_icassp2022, per mic) -> out
// The RES stage gets the linear stage's output as its "mic" and the unmodified far end as its reference; the linear
// stage has no latency, so the two stay aligned. The neural AECs were trained on raw mic + far end, so here they see a
// signal with most of the echo already removed (a domain shift; the experiment measures whether it still helps).
// Block: the RES stage's native block (dtln_aec 128) or the runner hop; the linear stage runs at that block, so
// `res=none` at the same block is the like-for-like control. Latency = RES latency.
// Params: linear=pbfdaf_vss  res=dtln_aec|ms_aec_icassp2022|none  lin_<k>=<v> / res_<k>=<v> -> stage parameter <k>.
#include <memory>
#include <stdexcept>
#include <string>

#include "core/module.h"

namespace mapoc {

class CascadeAec : public Aec {
 public:
  std::string name() const override { return "cascade"; }
  void prepare(const StreamInfo& s, const Params& p) override {
    lin_type_ = p.str("linear", "pbfdaf_vss");
    res_type_ = p.str("res", "dtln_aec");
    Params lp, rp;
    for (const auto& [k, v] : p.kv) {
      if (k.rfind("lin_", 0) == 0) lp.kv[k.substr(4)] = v;
      if (k.rfind("res_", 0) == 0) rp.kv[k.substr(4)] = v;
    }
    StreamInfo si = s;
    res_.reset();
    if (res_type_ != "none") {
      res_ = make_aec(res_type_);
      res_->prepare(s, rp);
      if (res_->block_samples() > 0) si.hop = res_->block_samples();
    }
    block_ = si.hop;
    lin_ = make_aec(lin_type_);
    lin_->prepare(si, lp);
    if (lin_->latency_samples() != 0)
      throw std::invalid_argument("cascade: linear stage must have zero latency (far end would be misaligned)");
    if (lin_->block_samples() > 0 && lin_->block_samples() != block_)
      throw std::invalid_argument("cascade: linear / RES block sizes differ");
  }
  void reset() override {
    lin_->reset();
    if (res_) res_->reset();
  }
  int block_samples() const override { return block_; }
  int latency_samples() const override { return res_ ? res_->latency_samples() : 0; }
  bool linear_subtractive() const override { return !res_ && lin_->linear_subtractive(); }
  std::string stats_json() const override {
    std::string j = "\"linear\":\"" + lin_type_ + "\",\"res\":\"" + res_type_ + "\",\"linear_stats\":{" +
                    lin_->stats_json() + "}";
    if (res_) j += ",\"res_stats\":{" + res_->stats_json() + "}";
    // device / licence at top level as for the single modules
    if (res_) {
      const std::string rs = res_->stats_json();
      for (const char* key : {"\"executed_device\":", "\"weights_license\":"}) {
        const size_t i = rs.find(key);
        if (i == std::string::npos) continue;
        const size_t a = rs.find('"', i + std::string(key).size()), b = rs.find('"', a + 1);
        j += "," + std::string(key) + rs.substr(a, b - a + 1);
      }
    }
    return j;
  }
  void push_render(const AudioView& ref) override {
    lin_->push_render(ref);
    if (res_) res_->push_render(ref);
  }
  void process_capture(AudioView mic, FrameCtx& ctx) override {
    lin_->process_capture(mic, ctx);
    if (res_) res_->process_capture(mic, ctx);
  }

 private:
  std::string lin_type_, res_type_;
  std::unique_ptr<Aec> lin_, res_;
  int block_ = 0;
};

std::unique_ptr<Aec> make_cascade_aec() { return std::make_unique<CascadeAec>(); }

}  // namespace mapoc
