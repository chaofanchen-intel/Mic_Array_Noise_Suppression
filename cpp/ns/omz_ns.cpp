// AI NS: stateful streaming waveform models through OvModel (architecture §7). Contract: one waveform patch in,
// one patch out, every state input fed from its paired state output of the previous call, all zeros on the first
// call; the input -> output shift is read from the model's "delay" output.
//   type denseunet_ll : OMZ noise-suppression-denseunet-ll-0001 (16 kHz, 128-sample / 8 ms patch, 39 state pairs
//                       inp_state_k -> out_state_k, shift 384 samples = 24 ms; Apache-2.0, IR + SHA-384 pinned in
//                       models/omz/).
//   type dfn3         : DeepFilterNet3 (48 kHz, 480-sample / 10 ms hop; official DF3 weights, MIT OR Apache-2.0),
//                       exported by scripts/export_dfn3.py as one graph (STFT, ERB features, the three networks,
//                       deep filter, ISTFT) with state pairs X -> new_X; states are stored as offsets from their
//                       initial value, so zeros are the initial state; the export adds the measured "delay" output.
//                       On the NPU (FP16 only) the default is dfn3_stream_fp16.onnx (export --fp16): the same model
//                       with the spectrum rescaled into the FP16 range; the plain graph is 6 dB SNR there, unusable.
// One OvModel (own states) per processed channel. Params:
//   model=<xml>  device=CPU|GPU|NPU  precision=f32|f16|bf16 (CPU/GPU)  threads=1 (CPU)  allow_fallback=0
//   level_dbfs=<target, 0 = off>  level_tau_s=1
// Level normaliser (default on for dfn3 at -26 dBFS, the P.56 nominal level; off for denseunet_ll): DF3 suppresses
// speech captured far below the level of its training data (RealMAN at -45..-50 dBFS loses up to 25 dB SI-SDR), as a
// device without capture gain / AGC would. Causal: gain g = sqrt(target / P) from the running mean square P
// (one-pole, tau level_tau_s, initialised on the first block), clamped to [-20, +40] dB; the output block is divided
// by the gain that was applied to its input (latency / block blocks earlier), so the module stays level-preserving.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/module.h"
#include "infer/ov_model.h"

#ifndef MAPOC_MODELS_DIR
#define MAPOC_MODELS_DIR "models"
#endif

namespace mapoc {

class OmzNs : public NoiseSuppressor {
 public:
  struct Spec {
    std::string model, in, out, state_in_prefix, state_out_prefix, license;
    int fs;
    double level_dbfs;   // default level-normaliser target, 0 = off
    std::string model_npu = {};   // default model on the NPU (FP16-only) if it differs from `model`
  };
  OmzNs(std::string type, Spec spec) : type_(std::move(type)), spec_(std::move(spec)) {}
  std::string name() const override { return type_; }
  void prepare(const StreamInfo& s, const Params& p) override {
    if (s.fs != spec_.fs) throw std::invalid_argument(type_ + ": model is " + std::to_string(spec_.fs) + " Hz only");
    device_ = p.str("device", "CPU");
    const std::string& def = device_ == "NPU" && !spec_.model_npu.empty() ? spec_.model_npu : spec_.model;
    model_ = p.str("model", std::string(MAPOC_MODELS_DIR) + "/" + def);
    precision_ = p.str("precision", device_ == "NPU" ? "" : "f32");
    threads_ = int(p.num("threads", 1));
    const bool fallback = p.num("allow_fallback", 0) != 0;
    const int C = std::max(1, s.num_mics);
    m_.clear();
    for (int c = 0; c < C; ++c) {
      auto m = std::make_unique<OvModel>();
      m->load(model_, device_, precision_, fallback, threads_);
      bind(*m);
      m_.push_back(std::move(m));
    }
    // shift from the model itself (one call on zeros), then back to the initial state
    auto& m0 = *m_[0];
    m0.infer();
    const int di = m0.find_output("delay");
    latency_ = di >= 0 ? int(m0.output_scalar(di)) : int(p.num("latency", -1));
    if (latency_ < 0) throw std::runtime_error(type_ + ": model has no 'delay' output; pass latency=<samples>");
    level_dbfs_ = p.num("level_dbfs", spec_.level_dbfs);
    level_tau_s_ = p.num("level_tau_s", 1.0);
    lvl_alpha_ = std::exp(-double(block_) / (level_tau_s_ * s.fs));
    if (level_dbfs_ != 0 && latency_ % block_ != 0)
      throw std::invalid_argument(type_ + ": level_dbfs needs latency to be a multiple of the block");
    gdelay_ = latency_ / block_;
    reset();
    calls0_ = m0.infer_calls();
    us0_ = m0.infer_us_total();
  }
  void reset() override {
    for (auto& m : m_) m->reset_states();
    pow_.assign(m_.size(), -1.0);
    ghist_.assign(m_.size(), std::deque<double>(size_t(gdelay_), 1.0));
  }
  int block_samples() const override { return block_; }
  int latency_samples() const override { return latency_; }
  std::string stats_json() const override {
    double us = 0;
    long n = 0;
    for (size_t c = 0; c < m_.size(); ++c) {
      us += m_[c]->infer_us_total() - (c == 0 ? us0_ : 0);
      n += m_[c]->infer_calls() - (c == 0 ? calls0_ : 0);
    }
    return "\"executed_device\":\"" + (m_.empty() ? std::string() : m_[0]->executed_device()) + "\",\"precision\":\"" +
           precision_ + "\",\"threads\":" + std::to_string(threads_) + ",\"compile_ms\":" +
           std::to_string(m_.empty() ? 0.0 : m_[0]->compile_ms()) + ",\"infer_us_mean\":" +
           std::to_string(n ? us / double(n) : 0.0) + ",\"weights_license\":\"" + spec_.license + "\",\"states\":" + std::to_string(states_) + ",\"level_dbfs\":" + std::to_string(level_dbfs_) +
           ",\"model\":\"" + model_ + "\"";
  }
  void process(AudioView io, FrameCtx&) override {
    for (int c = 0; c < io.channels; ++c) {
      auto& m = *m_[size_t(c)];
      float* x = io.ch(c);
      if (level_dbfs_ == 0) {
        std::memcpy(m.input(in_), x, sizeof(float) * size_t(block_));
        m.infer();
        std::memcpy(x, m.output(out_), sizeof(float) * size_t(block_));
        continue;
      }
      double e = 0;
      for (int i = 0; i < block_; ++i) e += double(x[i]) * x[i];
      e /= block_;
      double& P = pow_[size_t(c)];
      P = P < 0 ? e : lvl_alpha_ * P + (1 - lvl_alpha_) * e;
      const double target = std::pow(10.0, level_dbfs_ / 10.0);
      const double g = std::clamp(std::sqrt(target / std::max(P, 1e-20)), 0.1, 100.0);   // -20 .. +40 dB
      auto& h = ghist_[size_t(c)];
      h.push_back(g);
      const double gout = h.front();   // gain applied to the input this output block comes from
      h.pop_front();
      float* in = m.input(in_);
      for (int i = 0; i < block_; ++i) in[i] = float(x[i] * g);
      m.infer();
      const float* y = m.output(out_);
      for (int i = 0; i < block_; ++i) x[i] = float(y[i] / gout);
    }
  }

 private:
  void bind(OvModel& m) {
    in_ = m.find_input(spec_.in);
    out_ = m.find_output(spec_.out);
    if (in_ < 0 || out_ < 0) throw std::runtime_error(type_ + ": model lacks '" + spec_.in + "' / '" + spec_.out + "'");
    block_ = int(m.input_size(in_));
    if (int(m.output_size(out_)) != block_) throw std::runtime_error(type_ + ": input/output patch sizes differ");
    states_ = 0;
    for (int i = 0; i < m.num_inputs(); ++i) {
      if (i == in_) continue;
      const std::string n = m.input_name(i);
      const std::string& pi = spec_.state_in_prefix;
      if (n.rfind(pi, 0) != 0) throw std::runtime_error(type_ + ": unexpected input " + n);
      const int o = m.find_output(spec_.state_out_prefix + n.substr(pi.size()));
      if (o < 0) throw std::runtime_error(type_ + ": no output for state " + n);
      m.link_state(i, o);
      ++states_;
    }
  }
  std::string type_;
  Spec spec_;
  std::string model_, device_, precision_;
  int threads_ = 1, block_ = 0, latency_ = 0, in_ = -1, out_ = -1, states_ = 0, gdelay_ = 0;
  double level_dbfs_ = 0, level_tau_s_ = 1, lvl_alpha_ = 0;
  std::vector<double> pow_;
  std::vector<std::deque<double>> ghist_;
  long calls0_ = 0;
  double us0_ = 0;
  std::vector<std::unique_ptr<OvModel>> m_;
};

std::unique_ptr<NoiseSuppressor> make_omz_ns(const std::string& type) {
  if (type == "denseunet_ll")
    return std::make_unique<OmzNs>(
        type, OmzNs::Spec{"omz/noise-suppression-denseunet-ll-0001/FP32/noise-suppression-denseunet-ll-0001.xml",
                          "input", "output", "inp_state_", "out_state_", "Apache-2.0 (OMZ)", 16000, 0.0});
  if (type == "dfn3")
    return std::make_unique<OmzNs>(type, OmzNs::Spec{"dfn3/dfn3_stream.onnx", "input_frame", "enhanced_audio_frame", "",
                                                     "new_", "MIT OR Apache-2.0 (DeepFilterNet3)", 48000, -26.0,
                                                     "dfn3/dfn3_stream_fp16.onnx"});
  return nullptr;
}

}  // namespace mapoc
