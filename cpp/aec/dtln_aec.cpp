// AI AEC: DTLN-aec (Westhausen & Meyer, ICASSP 2021, 3rd in the AEC Challenge 2021), the upstream TFLite models
// read directly by OpenVINO through OvModel.
//   models/dtln_aec/dtln_aec_<units>_{1,2}.tflite, units = 128 | 256 | 512 (1.8M / 3.9M / 10.4M parameters;
//   512 is the challenge entry). Repo commit in models/dtln_aec/COMMIT.
//   LICENCE: repo MIT (code and the TFLite weights shipped in it); trained on DNS / AEC Challenge data whose parts
//   carry their own terms -> research / evaluation use; commercial use needs legal review.
// Upstream contract (run_aec.py): 16 kHz, 512-sample frames, 128-sample shift, rectangular window, no scaling.
//   stage 1: |rfft(mic frame)| [1,1,257], state [1,2,U,2], |rfft(far frame)| [1,1,257] -> mask [1,1,257], state
//   stage 2: irfft(mask * rfft(mic frame)) [1,1,512], state, far frame [1,1,512] -> frame [1,1,512], state
//   overlap-add of the stage-2 frames (no synthesis window). Each output hop is complete once the frame that ends
//   with it has been added, so input-to-output delay = 512 - 128 = 384 samples (24 ms); states are zero at start.
// Single-mic model: C mics -> C independent instances with the same far end (R = 1; M->M or 1x1). It removes
// echo and noise together (trained for both), so it is a suppressor, not linear-subtractive.
// Params: units=512 model_dir=<dir> device=CPU|GPU|NPU precision=f32 threads=1 allow_fallback=0
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/module.h"
#include "infer/ov_model.h"
#include "kernels/kfft.h"

#ifndef MAPOC_MODELS_DIR
#define MAPOC_MODELS_DIR "models"
#endif

namespace mapoc {

class DtlnAec : public Aec {
 public:
  static constexpr int kLen = 512, kHop = 128, kBins = 257;
  std::string name() const override { return "dtln_aec"; }
  void prepare(const StreamInfo& s, const Params& p) override {
    if (s.fs != 16000) throw std::invalid_argument("dtln_aec: 16 kHz model");
    if (s.num_refs != 1) throw std::invalid_argument("dtln_aec: needs exactly one reference (R = 1)");
    units_ = int(p.num("units", 512));
    if (units_ != 128 && units_ != 256 && units_ != 512) throw std::invalid_argument("dtln_aec: units 128|256|512");
    const std::string dir = p.str("model_dir", std::string(MAPOC_MODELS_DIR) + "/dtln_aec");
    const std::string base = dir + "/dtln_aec_" + std::to_string(units_);
    device_ = p.str("device", "CPU");
    precision_ = p.str("precision", device_ == "NPU" ? "" : "f32");
    threads_ = int(p.num("threads", 1));
    const bool fallback = p.num("allow_fallback", 0) != 0;
    fmem_.assign(kfft_mem_size(kLen), 0);
    fft_ = kfft_init(kLen, fmem_.data(), fmem_.size());
    if (!fft_) throw std::runtime_error("dtln_aec: kfft_init");
    F_.assign(kBins, kcpx{0, 0});
    fmag_.assign(kBins, 0.f);
    far_.assign(kLen, 0.f);
    ch_.clear();
    for (int c = 0; c < s.num_mics; ++c) {
      auto ch = std::make_unique<Chan>();
      // port order = TFLite subgraph order, as indexed by run_aec.py: (signal, state, far end) -> (signal, state)
      for (int st = 0; st < 2; ++st) {
        OvModel& m = ch->m[st];
        m.load(base + "_" + std::to_string(st + 1) + ".tflite", device_, precision_, fallback, threads_);
        const size_t n = st == 0 ? kBins : kLen;
        if (m.num_inputs() != 3 || m.num_outputs() != 2 || m.input_size(0) != n || m.input_size(2) != n ||
            m.output_size(0) != n || m.input_size(1) != size_t(4 * units_) || m.output_size(1) != m.input_size(1))
          throw std::runtime_error("dtln_aec: unexpected model I/O in " + base);
        m.link_state(1, 1);
      }
      ch->x.assign(kLen, 0.f);
      ch->ola.assign(kLen, 0.f);
      ch->X.assign(kBins, kcpx{0, 0});
      ch_.push_back(std::move(ch));
    }
    reset();
  }
  void reset() override {
    std::fill(far_.begin(), far_.end(), 0.f);
    for (auto& c : ch_) {
      c->m[0].reset_states();
      c->m[1].reset_states();
      std::fill(c->x.begin(), c->x.end(), 0.f);
      std::fill(c->ola.begin(), c->ola.end(), 0.f);
    }
  }
  int block_samples() const override { return kHop; }
  int latency_samples() const override { return kLen - kHop; }
  std::string stats_json() const override {
    double us = 0;
    long n = 0;
    for (const auto& c : ch_) {
      us += c->m[0].infer_us_total() + c->m[1].infer_us_total();
      n += c->m[0].infer_calls();   // one frame = stage 1 + stage 2
    }
    return "\"executed_device\":\"" + (ch_.empty() ? std::string() : ch_[0]->m[0].executed_device()) +
           "\",\"precision\":\"" + precision_ + "\",\"threads\":" + std::to_string(threads_) +
           ",\"units\":" + std::to_string(units_) +
           ",\"compile_ms\":" + std::to_string(ch_.empty() ? 0.0 : ch_[0]->m[0].compile_ms() + ch_[0]->m[1].compile_ms()) +
           ",\"infer_us_mean\":" + std::to_string(n ? us / double(n) : 0.0) + ",\"effective_C\":" +
           std::to_string(ch_.size()) +
           ",\"weights_license\":\"MIT repo incl. TFLite weights; DNS/AEC Challenge training data: research/eval only\"";
  }
  void push_render(const AudioView& ref) override {
    std::copy(far_.begin() + kHop, far_.end(), far_.begin());
    std::copy(ref.ch(0), ref.ch(0) + kHop, far_.end() - kHop);
  }
  void process_capture(AudioView mic, FrameCtx&) override {
    kfft_forward(fft_, far_.data(), F_.data());
    for (int k = 0; k < kBins; ++k) fmag_[size_t(k)] = std::hypot(F_[size_t(k)].r, F_[size_t(k)].i);
    for (int c = 0; c < mic.channels; ++c) {
      Chan& ch = *ch_[size_t(c)];
      std::copy(ch.x.begin() + kHop, ch.x.end(), ch.x.begin());
      std::copy(mic.ch(c), mic.ch(c) + kHop, ch.x.end() - kHop);
      kfft_forward(fft_, ch.x.data(), ch.X.data());
      OvModel& m1 = ch.m[0];
      float* mag = m1.input(0);
      for (int k = 0; k < kBins; ++k) mag[k] = std::hypot(ch.X[size_t(k)].r, ch.X[size_t(k)].i);
      std::copy(fmag_.begin(), fmag_.end(), m1.input(2));
      m1.infer();
      const float* g = m1.output(0);
      for (int k = 0; k < kBins; ++k) { ch.X[size_t(k)].r *= g[k]; ch.X[size_t(k)].i *= g[k]; }
      OvModel& m2 = ch.m[1];
      kfft_inverse(fft_, ch.X.data(), m2.input(0));
      std::copy(far_.begin(), far_.end(), m2.input(2));
      m2.infer();
      const float* y = m2.output(0);
      std::copy(ch.ola.begin() + kHop, ch.ola.end(), ch.ola.begin());
      std::fill(ch.ola.end() - kHop, ch.ola.end(), 0.f);
      for (int i = 0; i < kLen; ++i) ch.ola[size_t(i)] += y[i];
      std::copy(ch.ola.begin(), ch.ola.begin() + kHop, mic.ch(c));
    }
  }

 private:
  struct Chan {
    OvModel m[2];
    std::vector<float> x, ola;
    std::vector<kcpx> X;
  };
  int units_ = 512, threads_ = 1;
  std::string device_, precision_;
  std::vector<unsigned char> fmem_;
  kfft* fft_ = nullptr;
  std::vector<kcpx> F_;
  std::vector<float> fmag_, far_;
  std::vector<std::unique_ptr<Chan>> ch_;
};

std::unique_ptr<Aec> make_dtln_aec() { return std::make_unique<DtlnAec>(); }

}  // namespace mapoc
