// AEC cascade: linear AEC followed by a residual-echo suppressor (RES), both through the Aec interface.
//   capture -> linear (e.g. pbfdaf_vss, M -> M, latency 0) -> RES (e.g. dtln_aec / ms_aec_icassp2022, per mic) -> out
// The RES stage gets the linear stage's output as its "mic" and the unmodified far end as its reference; the linear
// stage has no latency, so the two stay aligned. The neural AECs were trained on raw mic + far end, so here they see a
// signal with most of the echo already removed (a domain shift; the experiment measures whether it still helps).
// Block: the RES stage's native block (dtln_aec 128) or the runner hop; the linear stage runs at that block, so
// `res=none` at the same block is the like-for-like control. Latency = RES latency.
// Params: linear=pbfdaf_vss  res=dtln_aec|ms_aec_icassp2022|pf|nsres_<ns>|none  post=<ns type>|none
//         lin_<k>=<v> / res_<k>=<v> / post_<k>=<v> -> stage parameter <k>.
// res=pf (classical post-filter, cpp/aec/res_pf_aec.cpp) gets the linear stage's echo estimate yhat = mic - e, so the
// linear stage must be linear-subtractive (pbfdaf_vss). post = an NS after the RES on every channel (render-free;
// e.g. dfn3 at 48 kHz, dfn3_rs / denseunet_ll at 16 kHz); its native block sets the cascade block when the RES has
// none, and its latency adds to the RES latency.
#include <algorithm>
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
    post_type_ = p.str("post", "none");
    Params lp, rp, pp;
    for (const auto& [k, v] : p.kv) {
      if (k.rfind("lin_", 0) == 0) lp.kv[k.substr(4)] = v;
      if (k.rfind("res_", 0) == 0) rp.kv[k.substr(4)] = v;
      if (k.rfind("post_", 0) == 0) pp.kv[k.substr(5)] = v;
    }
    StreamInfo si = s;
    post_.reset();
    if (post_type_ != "none") {   // the NS block (if any) fixes the cascade block; prepared again below at that block
      post_ = make_ns(post_type_);
      StreamInfo sp = s;
      sp.num_refs = 0;
      post_->prepare(sp, pp);
      if (post_->block_samples() > 0) si.hop = post_->block_samples();
    }
    res_.reset();
    if (res_type_ != "none") {
      res_ = make_aec(res_type_);
      StreamInfo sr = s;
      sr.hop = si.hop;
      res_->prepare(sr, rp);
      if (res_->block_samples() > 0) {
        if (post_ && post_->block_samples() > 0 && post_->block_samples() != res_->block_samples())
          throw std::invalid_argument("cascade: RES / post NS block sizes differ");
        si.hop = res_->block_samples();
      }
    }
    if (post_ && si.hop != s.hop) {
      StreamInfo sp = si;
      sp.num_refs = 0;
      post_->prepare(sp, pp);
    }
    block_ = si.hop;
    yhat_.resize(s.num_mics, block_);
    din_.resize(s.num_mics, block_);
    lin_ = make_aec(lin_type_);
    lin_->prepare(si, lp);
    if (lin_->latency_samples() != 0)
      throw std::invalid_argument("cascade: linear stage must have zero latency (far end would be misaligned)");
    if (lin_->block_samples() > 0 && lin_->block_samples() != block_)
      throw std::invalid_argument("cascade: linear / RES block sizes differ");
    if (res_ && res_->needs_echo_estimate() && !lin_->linear_subtractive())
      throw std::invalid_argument("cascade: res=pf needs a linear-subtractive linear stage (pbfdaf_vss)");
  }
  void reset() override {
    lin_->reset();
    if (res_) res_->reset();
    if (post_) post_->reset();
  }
  int block_samples() const override { return block_; }
  int latency_samples() const override {
    return (res_ ? res_->latency_samples() : 0) + (post_ ? post_->latency_samples() : 0);
  }
  bool linear_subtractive() const override { return !res_ && !post_ && lin_->linear_subtractive(); }
  std::string stats_json() const override {
    std::string j = "\"linear\":\"" + lin_type_ + "\",\"res\":\"" + res_type_ + "\",\"post\":\"" + post_type_ +
                    "\",\"linear_stats\":{" + lin_->stats_json() + "}";
    if (res_) j += ",\"res_stats\":{" + res_->stats_json() + "}";
    if (post_) j += ",\"post_stats\":{" + post_->stats_json() + "}";
    // device / licence at top level as for the single modules (the neural stage's, if any)
    const std::string rs = (res_ && !res_->needs_echo_estimate() ? res_->stats_json() : std::string()) +
                           (post_ ? post_->stats_json() : std::string());
    {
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
    const bool pf = res_ && res_->needs_echo_estimate();
    if (pf)
      for (int c = 0; c < mic.channels; ++c) std::copy(mic.ch(c), mic.ch(c) + mic.frames, din_.ch(c));
    lin_->process_capture(mic, ctx);
    if (pf) {
      for (int c = 0; c < mic.channels; ++c)
        for (int n = 0; n < mic.frames; ++n) yhat_.ch(c)[n] = din_.ch(c)[n] - mic.ch(c)[n];
      yv_ = AudioView{yhat_.ch(0), mic.channels, mic.frames, yhat_.frames()};
      res_->set_echo_estimate(&yv_);
    }
    if (res_) res_->process_capture(mic, ctx);
    if (post_) post_->process(mic, ctx);
  }

 private:
  std::string lin_type_, res_type_, post_type_;
  std::unique_ptr<Aec> lin_, res_;
  std::unique_ptr<NoiseSuppressor> post_;
  AudioBuf yhat_, din_;
  AudioView yv_{};
  int block_ = 0;
};

std::unique_ptr<Aec> make_cascade_aec() { return std::make_unique<CascadeAec>(); }

}  // namespace mapoc
