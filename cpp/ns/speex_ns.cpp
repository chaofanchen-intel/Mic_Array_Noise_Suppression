// Host wrapper: SpeexDSP 1.2.1 preprocessor (speex_preprocess.h), denoise only (AGC / VAD / dereverb off).
// Third-party code appears only in this file (architecture §11.1). PCM16 API: float [-1,1] <-> int16 with
// saturation; clipped samples are counted. One state per channel. Latency is measured, see docs/Benchmark_Results.md.
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/module.h"
#include "speex/speex_preprocess.h"

namespace mapoc {

class SpeexNs : public NoiseSuppressor {
 public:
  ~SpeexNs() override { destroy(); }
  std::string name() const override { return "speex_ns"; }
  void prepare(const StreamInfo& s, const Params& p) override {
    destroy();
    fs_ = s.fs;
    block_ = int(std::lround(p.num("frame_ms", 10) * s.fs / 1000.0));
    suppress_db_ = int(p.num("noise_suppress_db", -15));
    latency_ = int(p.num("latency", block_));   // measured: one frame (tests/cpp/test_modules.cpp)
    const int C = std::max(1, s.num_mics);
    for (int c = 0; c < C; ++c) st_.push_back(create());
    pcm_.assign(size_t(block_), 0);
  }
  void reset() override {   // rebuild (non-real-time path): speex has no explicit reset for the preprocessor
    const size_t C = st_.size();
    destroy();
    for (size_t c = 0; c < C; ++c) st_.push_back(create());
  }
  int block_samples() const override { return block_; }
  int latency_samples() const override { return latency_; }
  std::string stats_json() const override { return "\"clipped_samples\":" + std::to_string(clipped_); }
  void process(AudioView io, FrameCtx&) override {
    for (int c = 0; c < io.channels; ++c) {
      float* x = io.ch(c);
      for (int n = 0; n < block_; ++n) {
        const float v = std::round(x[n] * 32768.f);
        if (v > 32767.f || v < -32768.f) ++clipped_;
        pcm_[size_t(n)] = spx_int16_t(std::clamp(v, -32768.f, 32767.f));
      }
      speex_preprocess_run(st_[size_t(c)], pcm_.data());
      for (int n = 0; n < block_; ++n) x[n] = float(pcm_[size_t(n)]) / 32768.f;
    }
  }

 private:
  SpeexPreprocessState* create() {
    SpeexPreprocessState* st = speex_preprocess_state_init(block_, fs_);
    if (!st) throw std::runtime_error("speex_preprocess_state_init failed");
    int on = 1, off = 0, sup = suppress_db_;
    speex_preprocess_ctl(st, SPEEX_PREPROCESS_SET_DENOISE, &on);
    speex_preprocess_ctl(st, SPEEX_PREPROCESS_SET_AGC, &off);
    speex_preprocess_ctl(st, SPEEX_PREPROCESS_SET_DEREVERB, &off);
    speex_preprocess_ctl(st, SPEEX_PREPROCESS_SET_NOISE_SUPPRESS, &sup);
    return st;
  }
  void destroy() {
    for (auto* s : st_) speex_preprocess_state_destroy(s);
    st_.clear();
  }
  int fs_ = 0, block_ = 0, suppress_db_ = -15, latency_ = 0;
  long clipped_ = 0;
  std::vector<SpeexPreprocessState*> st_;
  std::vector<spx_int16_t> pcm_;
};

std::unique_ptr<NoiseSuppressor> make_speex_ns() { return std::make_unique<SpeexNs>(); }

}  // namespace mapoc
