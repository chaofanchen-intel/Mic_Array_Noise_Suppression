// AI NS: RNNoise (Xiph; code and model BSD-3-Clause, vendored in cpp/3rdparty/rnnoise, model from
// scripts/fetch_models.py). 48 kHz only, 480-sample (10 ms) frames, one DenoiseState per channel with the built-in
// default model. The library works on 16-bit-scaled floats: input * 32768, output / 32768. Latency: two frames
// (20 ms; analysis / synthesis overlap plus one frame of delay in the library's pipeline), measured by mapoc_latency. Below 48 kHz use rnnoise_rs (cpp/ns/resample_ns.cpp).
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/module.h"
#include "rnnoise.h"

namespace mapoc {

class RnnoiseNs : public NoiseSuppressor {
 public:
  ~RnnoiseNs() override { destroy(); }
  std::string name() const override { return "rnnoise"; }
  void prepare(const StreamInfo& s, const Params&) override {
    if (s.fs != 48000) throw std::invalid_argument("rnnoise: 48 kHz only (use rnnoise_rs at 16 / 24 kHz)");
    block_ = rnnoise_get_frame_size();
    C_ = std::max(1, s.num_mics);
    buf_.assign(size_t(block_), 0.f);
    reset();
  }
  void reset() override {
    destroy();
    for (int c = 0; c < C_; ++c) {
      DenoiseState* st = rnnoise_create(nullptr);
      if (!st) throw std::runtime_error("rnnoise_create failed");
      st_.push_back(st);
    }
  }
  int block_samples() const override { return block_; }
  int latency_samples() const override { return 2 * block_; }
  std::string stats_json() const override {
    return "\"weights_license\":\"BSD-3-Clause (RNNoise, Xiph)\",\"mean_vad\":" + std::to_string(nv_ ? vad_ / nv_ : 0.0);
  }
  void process(AudioView io, FrameCtx&) override {
    for (int c = 0; c < io.channels; ++c) {
      float* x = io.ch(c);
      for (int i = 0; i < block_; ++i) buf_[size_t(i)] = x[i] * 32768.f;
      vad_ += rnnoise_process_frame(st_[size_t(c)], buf_.data(), buf_.data());
      ++nv_;
      for (int i = 0; i < block_; ++i) x[i] = buf_[size_t(i)] / 32768.f;
    }
  }

 private:
  void destroy() {
    for (auto* s : st_) rnnoise_destroy(s);
    st_.clear();
  }
  std::vector<DenoiseState*> st_;
  std::vector<float> buf_;
  int block_ = 480, C_ = 1;
  double vad_ = 0;
  long nv_ = 0;
};

std::unique_ptr<NoiseSuppressor> make_rnnoise_ns() { return std::make_unique<RnnoiseNs>(); }

}  // namespace mapoc
