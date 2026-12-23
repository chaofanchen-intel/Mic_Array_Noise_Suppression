// Host wrapper: SpeexDSP 1.2.1 linear MDF AEC followed by SpeexDSP's own residual-echo suppressor (the preprocessor
// with SPEEX_PREPROCESS_SET_ECHO_STATE), i.e. the standard Speex echo-cancellation pipeline (BSD-3-Clause).
// Type "speex_mdf_res". One mono MDF state + one preprocessor per mic: speex_echo_get_residual() reads the
// residual-echo estimate of a single channel, so the shared-control multichannel state of speex_mdf cannot drive
// per-mic suppressors. For C = 1 the MDF part is the same native mono API as speex_mdf.
// The preprocessor's gain needs its noise suppressor enabled (preprocess.c applies no gain when denoise is off), so
// stationary noise is suppressed too: noise_suppress_db (default -15, the SpeexDSP default). Echo suppression floors:
// echo_suppress_db (default -40) / echo_suppress_active_db (default -15, while near-end speech is likely).
// AGC and dereverberation off (VAD is off by default; setting it prints a deprecation warning). PCM16 in / out with saturation (as speex_mdf). Params: frame_ms, filter_ms,
// noise_suppress_db, echo_suppress_db, echo_suppress_active_db.
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/module.h"
#include "speex/speex_echo.h"
#include "speex/speex_preprocess.h"

namespace mapoc {

class SpeexResAec : public Aec {
 public:
  ~SpeexResAec() override { destroy(); }
  std::string name() const override { return "speex_mdf_res"; }
  void prepare(const StreamInfo& s, const Params& p) override {
    if (s.num_refs != 1) throw std::invalid_argument("speex_mdf_res: needs exactly R = 1 reference");
    fs_ = s.fs; C_ = std::max(1, s.num_mics);
    block_ = int(std::lround(p.num("frame_ms", 10) * s.fs / 1000.0));
    filter_ = int(std::lround(p.num("filter_ms", 200) * s.fs / 1000.0));
    ns_db_ = int(p.num("noise_suppress_db", -15));
    es_db_ = int(p.num("echo_suppress_db", -40));
    esa_db_ = int(p.num("echo_suppress_active_db", -15));
    rec_.assign(size_t(block_), 0);
    play_.assign(size_t(block_), 0);
    out_.assign(size_t(block_), 0);
    build();
  }
  void reset() override { build(); }
  int block_samples() const override { return block_; }
  int latency_samples() const override { return block_; }   // the preprocessor's overlap-add: one frame
  std::string stats_json() const override {
    return "\"clipped_samples\":" + std::to_string(clipped_) + ",\"filter_samples\":" + std::to_string(filter_) +
           ",\"noise_suppress_db\":" + std::to_string(ns_db_) + ",\"echo_suppress_db\":" + std::to_string(es_db_) +
           ",\"echo_suppress_active_db\":" + std::to_string(esa_db_) +
           ",\"weights_license\":\"none (SpeexDSP, BSD-3-Clause)\"";
  }
  void push_render(const AudioView& ref) override {
    for (int n = 0; n < block_; ++n) play_[size_t(n)] = to16(ref.ch(0)[n]);
  }
  void process_capture(AudioView mic, FrameCtx&) override {
    for (int c = 0; c < C_; ++c) {
      for (int n = 0; n < block_; ++n) rec_[size_t(n)] = to16(mic.ch(c)[n]);
      speex_echo_cancellation(ec_[size_t(c)], rec_.data(), play_.data(), out_.data());
      speex_preprocess_run(pp_[size_t(c)], out_.data());
      for (int n = 0; n < block_; ++n) mic.ch(c)[n] = float(out_[size_t(n)]) / 32768.f;
    }
  }

 private:
  spx_int16_t to16(float x) {
    const float v = std::round(x * 32768.f);
    if (v > 32767.f || v < -32768.f) ++clipped_;
    return spx_int16_t(std::clamp(v, -32768.f, 32767.f));
  }
  void destroy() {
    for (auto* p : pp_) speex_preprocess_state_destroy(p);
    for (auto* e : ec_) speex_echo_state_destroy(e);
    pp_.clear();
    ec_.clear();
  }
  void build() {
    destroy();
    for (int c = 0; c < C_; ++c) {
      SpeexEchoState* e = speex_echo_state_init(block_, filter_);
      SpeexPreprocessState* p = speex_preprocess_state_init(block_, fs_);
      if (!e || !p) throw std::runtime_error("speex_mdf_res: init failed");
      int fs = fs_, on = 1, off = 0, ns = ns_db_, es = es_db_, esa = esa_db_;
      speex_echo_ctl(e, SPEEX_ECHO_SET_SAMPLING_RATE, &fs);
      speex_preprocess_ctl(p, SPEEX_PREPROCESS_SET_DENOISE, &on);
      speex_preprocess_ctl(p, SPEEX_PREPROCESS_SET_AGC, &off);
      speex_preprocess_ctl(p, SPEEX_PREPROCESS_SET_DEREVERB, &off);
      speex_preprocess_ctl(p, SPEEX_PREPROCESS_SET_NOISE_SUPPRESS, &ns);
      speex_preprocess_ctl(p, SPEEX_PREPROCESS_SET_ECHO_SUPPRESS, &es);
      speex_preprocess_ctl(p, SPEEX_PREPROCESS_SET_ECHO_SUPPRESS_ACTIVE, &esa);
      speex_preprocess_ctl(p, SPEEX_PREPROCESS_SET_ECHO_STATE, e);
      ec_.push_back(e);
      pp_.push_back(p);
    }
  }
  std::vector<SpeexEchoState*> ec_;
  std::vector<SpeexPreprocessState*> pp_;
  int fs_ = 0, C_ = 0, block_ = 0, filter_ = 0, ns_db_ = -15, es_db_ = -40, esa_db_ = -15;
  long clipped_ = 0;
  std::vector<spx_int16_t> rec_, play_, out_;
};

std::unique_ptr<Aec> make_speex_res_aec() { return std::make_unique<SpeexResAec>(); }

}  // namespace mapoc
