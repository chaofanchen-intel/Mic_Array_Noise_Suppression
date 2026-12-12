// AI NS: GTCRN (Rong et al., ICASSP 2024), streaming ONNX from the upstream repo through OvModel.
//   models/gtcrn/stream_onnx_models_gtcrn_simple.onnx (repo commit in models/gtcrn/COMMIT; weights: DNS3 checkpoint,
//   per upstream stream/gtcrn_stream.py). LICENCE: repo MIT; no separate weights licence is declared and the training
//   data (DNS Challenge 3) carries its own mixed terms -> research / evaluation use; commercial use needs legal review.
// Upstream contract: 16 kHz, STFT 512 / hop 256, periodic sqrt-Hann (torch.stft unnormalised, istft), one frame per
// call: mix [1,257,1,2] (re, im) -> enh [1,257,1,2]; conv_cache / tra_cache / inter_cache from the previous call
// (zeros first). Host STFT = kstft (frame 2*hop, same window and scaling) -> latency = one hop (256 samples, 16 ms).
// Params: model=<onnx> device=CPU|GPU|NPU precision=f32 threads=1 allow_fallback=0
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/module.h"
#include "infer/ov_model.h"
#include "kernels/kstft.h"

#ifndef MAPOC_MODELS_DIR
#define MAPOC_MODELS_DIR "models"
#endif

namespace mapoc {

class GtcrnNs : public NoiseSuppressor {
 public:
  static constexpr int kHop = 256, kBins = 257;
  std::string name() const override { return "gtcrn"; }
  void prepare(const StreamInfo& s, const Params& p) override {
    if (s.fs != 16000) throw std::invalid_argument("gtcrn: 16 kHz model");
    model_ = p.str("model", std::string(MAPOC_MODELS_DIR) + "/gtcrn/stream_onnx_models_gtcrn_simple.onnx");
    device_ = p.str("device", "CPU");
    precision_ = p.str("precision", device_ == "NPU" ? "" : "f32");
    threads_ = int(p.num("threads", 1));
    const bool fallback = p.num("allow_fallback", 0) != 0;
    const int C = std::max(1, s.num_mics);
    ch_.clear();
    for (int c = 0; c < C; ++c) {
      auto ch = std::make_unique<Chan>();
      ch->m.load(model_, device_, precision_, fallback, threads_);
      ch->in = ch->m.find_input("mix");
      ch->out = ch->m.find_output("enh");
      if (ch->in < 0 || ch->out < 0 || ch->m.input_size(ch->in) != size_t(2 * kBins))
        throw std::runtime_error("gtcrn: unexpected model I/O");
      for (const char* st : {"conv_cache", "tra_cache", "inter_cache"}) {
        const int i = ch->m.find_input(st), o = ch->m.find_output(std::string(st) + "_out");
        if (i < 0 || o < 0) throw std::runtime_error(std::string("gtcrn: missing state ") + st);
        ch->m.link_state(i, o);
      }
      const size_t sz = kstft_mem_size(kHop);
      ch->smem.resize(sz);
      ch->stft = kstft_init(kHop, ch->smem.data(), sz);
      ch->X.assign(kBins, kcpx{0, 0});
      ch_.push_back(std::move(ch));
    }
    reset();
  }
  void reset() override {
    for (auto& c : ch_) {
      c->m.reset_states();
      kstft_reset(c->stft);
    }
  }
  int block_samples() const override { return kHop; }
  int latency_samples() const override { return kHop; }
  std::string stats_json() const override {
    double us = 0;
    long n = 0;
    for (const auto& c : ch_) { us += c->m.infer_us_total(); n += c->m.infer_calls(); }
    return "\"executed_device\":\"" + (ch_.empty() ? std::string() : ch_[0]->m.executed_device()) +
           "\",\"precision\":\"" + precision_ + "\",\"threads\":" + std::to_string(threads_) +
           ",\"compile_ms\":" + std::to_string(ch_.empty() ? 0.0 : ch_[0]->m.compile_ms()) +
           ",\"infer_us_mean\":" + std::to_string(n ? us / double(n) : 0.0) +
           ",\"weights_license\":\"MIT repo, no separate weights licence; DNS3 training data: research/eval only\"";
  }
  void process(AudioView io, FrameCtx&) override {
    for (int c = 0; c < io.channels; ++c) {
      Chan& ch = *ch_[size_t(c)];
      kstft_analyze(ch.stft, io.ch(c), ch.X.data());
      float* in = ch.m.input(ch.in);
      for (int k = 0; k < kBins; ++k) { in[2 * k] = ch.X[size_t(k)].r; in[2 * k + 1] = ch.X[size_t(k)].i; }
      ch.m.infer();
      const float* y = ch.m.output(ch.out);
      for (int k = 0; k < kBins; ++k) ch.X[size_t(k)] = kcpx{y[2 * k], y[2 * k + 1]};
      kstft_synthesize(ch.stft, ch.X.data(), io.ch(c));
    }
  }

 private:
  struct Chan {
    OvModel m;
    int in = -1, out = -1;
    std::vector<unsigned char> smem;
    kstft* stft = nullptr;
    std::vector<kcpx> X;
  };
  std::string model_, device_, precision_;
  int threads_ = 1;
  std::vector<std::unique_ptr<Chan>> ch_;
};

std::unique_ptr<NoiseSuppressor> make_gtcrn_ns() { return std::make_unique<GtcrnNs>(); }

}  // namespace mapoc
