// AI AEC: Microsoft AEC Challenge ICASSP 2022 baseline ("DEC" model), ONNX from the upstream repo through OvModel.
//   models/ms_aec_icassp2022/baseline_icassp2022_dec-baseline-model-icassp2022.onnx (commit in COMMIT).
//   LICENCE: repo MIT (Microsoft); no separate model licence is declared; trained on AEC Challenge data whose parts
//   carry their own terms -> research / evaluation use; commercial use needs legal review.
// Upstream contract (baseline/icassp2022/enhance.py): 16 kHz, 20 ms periodic sqrt-Hann frames, 10 ms hop,
// 320-point DFT for mic and far end; feature = [log10(max(|Mic|^2, 1e-12)), log10(max(|Far|^2, 1e-12))] / 20
// (322 values) -> GRU (states h01/h02 <- hn1/hn2, zeros first) -> 161-bin magnitude mask on the mic spectrum,
// overlap-add with the same window. Host STFT = kstft(hop 160): identical framing -> latency one hop (160 samples).
// Single-mic model: C mics are processed by C independent instances with the same far end (R = 1; M->M or 1x1).
// It is a suppressor (mask), not linear-subtractive.
// Params: model=<onnx> device=CPU|GPU|NPU precision=f32 threads=1 allow_fallback=0
#include <algorithm>
#include <cmath>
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

class MsAecOnnx : public Aec {
 public:
  static constexpr int kHop = 160, kBins = 161;
  std::string name() const override { return "ms_aec_icassp2022"; }
  void prepare(const StreamInfo& s, const Params& p) override {
    if (s.fs != 16000) throw std::invalid_argument("ms_aec_icassp2022: 16 kHz model");
    if (s.num_refs != 1) throw std::invalid_argument("ms_aec_icassp2022: needs exactly one reference (R = 1)");
    model_ = p.str("model", std::string(MAPOC_MODELS_DIR) +
                                "/ms_aec_icassp2022/baseline_icassp2022_dec-baseline-model-icassp2022.onnx");
    device_ = p.str("device", "CPU");
    precision_ = p.str("precision", device_ == "NPU" ? "" : "f32");
    threads_ = int(p.num("threads", 1));
    const bool fallback = p.num("allow_fallback", 0) != 0;
    const size_t sz = kstft_mem_size(kHop);
    far_mem_.assign(sz, 0);
    far_ = kstft_init(kHop, far_mem_.data(), sz);
    F_.assign(kBins, kcpx{0, 0});
    farfeat_.assign(kBins, 0.f);
    ch_.clear();
    for (int c = 0; c < s.num_mics; ++c) {
      auto ch = std::make_unique<Chan>();
      ch->m.load(model_, device_, precision_, fallback, threads_, {{"input", {1, 1, 2 * kBins}}});
      ch->in = ch->m.find_input("input");
      ch->out = ch->m.find_output("output");
      const int h1 = ch->m.find_input("h01"), h2 = ch->m.find_input("h02");
      const int o1 = ch->m.find_output("hn1"), o2 = ch->m.find_output("hn2");
      if (ch->in < 0 || ch->out < 0 || h1 < 0 || h2 < 0 || o1 < 0 || o2 < 0 ||
          ch->m.output_size(ch->out) != size_t(kBins))
        throw std::runtime_error("ms_aec_icassp2022: unexpected model I/O");
      ch->m.link_state(h1, o1);
      ch->m.link_state(h2, o2);
      ch->smem.assign(sz, 0);
      ch->stft = kstft_init(kHop, ch->smem.data(), sz);
      ch->X.assign(kBins, kcpx{0, 0});
      ch_.push_back(std::move(ch));
    }
    ref_.assign(kHop, 0.f);
    reset();
  }
  void reset() override {
    kstft_reset(far_);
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
           ",\"infer_us_mean\":" + std::to_string(n ? us / double(n) : 0.0) + ",\"effective_C\":" +
           std::to_string(ch_.size()) +
           ",\"weights_license\":\"MIT repo, no separate model licence; AEC Challenge training data: research/eval only\"";
  }
  void push_render(const AudioView& ref) override { std::copy(ref.ch(0), ref.ch(0) + kHop, ref_.begin()); }
  void process_capture(AudioView mic, FrameCtx&) override {
    kstft_analyze(far_, ref_.data(), F_.data());
    for (int k = 0; k < kBins; ++k) farfeat_[size_t(k)] = logpow(F_[size_t(k)]) / 20.f;
    for (int c = 0; c < mic.channels; ++c) {
      Chan& ch = *ch_[size_t(c)];
      kstft_analyze(ch.stft, mic.ch(c), ch.X.data());
      float* in = ch.m.input(ch.in);
      for (int k = 0; k < kBins; ++k) {
        in[k] = logpow(ch.X[size_t(k)]) / 20.f;
        in[kBins + k] = farfeat_[size_t(k)];
      }
      ch.m.infer();
      const float* g = ch.m.output(ch.out);
      for (int k = 0; k < kBins; ++k) { ch.X[size_t(k)].r *= g[k]; ch.X[size_t(k)].i *= g[k]; }
      kstft_synthesize(ch.stft, ch.X.data(), mic.ch(c));
    }
  }

 private:
  static float logpow(kcpx x) { return std::log10(std::max(x.r * x.r + x.i * x.i, 1e-12f)); }
  struct Chan {
    OvModel m;
    int in = -1, out = -1;
    std::vector<unsigned char> smem;
    kstft* stft = nullptr;
    std::vector<kcpx> X;
  };
  std::string model_, device_, precision_;
  int threads_ = 1;
  std::vector<unsigned char> far_mem_;
  kstft* far_ = nullptr;
  std::vector<kcpx> F_;
  std::vector<float> farfeat_, ref_;
  std::vector<std::unique_ptr<Chan>> ch_;
};

std::unique_ptr<Aec> make_ms_aec_onnx() { return std::make_unique<MsAecOnnx>(); }

}  // namespace mapoc
