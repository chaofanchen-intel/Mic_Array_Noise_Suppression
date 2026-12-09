// Host wrapper: WebRTC AEC3 through APM (webrtc-audio-processing v2.1).
// Architecture §5.1: pipeline.multi_channel_capture = true so the capture stays C = M channels in and out
// (M->M); multi_channel_render = (R > 1). AEC3 may still downmix render internally (content detection), so the
// effective R is not inferred from buffer shapes -- only the configured value is reported. Echo canceller's
// mandatory high-pass filter stays on (enforce_high_pass_filtering default); NS / AGC off so that ERLE is
// the AEC's contribution. Output includes AEC3's nonlinear suppressor -> not linear-subtractive.
// GetLinearAecOutput (16 kHz mono linear residual) is not used as an echo estimate.
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/module.h"
#include "modules/audio_processing/include/audio_processing.h"

namespace mapoc {

class WebrtcAec3 : public Aec {
 public:
  std::string name() const override { return "webrtc_aec3"; }
  void prepare(const StreamInfo& s, const Params& p) override {
    if (s.num_refs < 1) throw std::invalid_argument("webrtc_aec3: needs R >= 1");
    fs_ = s.fs; C_ = s.num_mics; R_ = s.num_refs;
    block_ = s.fs / 100;
    delay_ms_ = int(p.num("stream_delay_ms", 0));
    hpf_ = p.num("hpf", 1) != 0;
    // measured capture-path alignment (tests/cpp/test_modules.cpp, AecLatency): 16 kHz 128, 48 kHz 430 samples
    const int def = s.fs == 16000 ? 128 : s.fs == 48000 ? 430 : -1;
    latency_ = int(p.num("latency", def));
    if (latency_ < 0) throw std::invalid_argument("webrtc_aec3: no measured latency for this fs; pass latency=<samples>");
    ref_.assign(size_t(R_) * block_, 0.f);
    rptr_.resize(size_t(R_));
    cptr_.resize(size_t(C_));
    build();
  }
  void reset() override { build(); ++rebuilds_; }
  int block_samples() const override { return block_; }
  int latency_samples() const override { return latency_; }
  std::string stats_json() const override {
    return "\"errors\":" + std::to_string(errors_) + ",\"rebuilds\":" + std::to_string(rebuilds_) +
           ",\"configured_C\":" + std::to_string(C_) + ",\"configured_R\":" + std::to_string(R_) +
           ",\"multi_channel_capture\":true";
  }
  void push_render(const AudioView& ref) override {
    for (int r = 0; r < R_; ++r) {
      std::copy(ref.ch(r), ref.ch(r) + block_, ref_.begin() + size_t(r) * block_);
      rptr_[size_t(r)] = ref_.data() + size_t(r) * block_;
    }
    webrtc::StreamConfig rc(fs_, size_t(R_));
    if (apm_->ProcessReverseStream(rptr_.data(), rc, rc, rptr_.data()) != webrtc::AudioProcessing::kNoError) ++errors_;
  }
  void process_capture(AudioView mic, FrameCtx&) override {
    for (int c = 0; c < C_; ++c) cptr_[size_t(c)] = mic.ch(c);
    webrtc::StreamConfig cc(fs_, size_t(C_));
    apm_->set_stream_delay_ms(delay_ms_);
    if (apm_->ProcessStream(cptr_.data(), cc, cc, cptr_.data()) != webrtc::AudioProcessing::kNoError) ++errors_;
  }

 private:
  void build() {
    webrtc::AudioProcessing::Config cfg;
    cfg.pipeline.multi_channel_capture = true;
    cfg.pipeline.multi_channel_render = R_ > 1;
    cfg.echo_canceller.enabled = true;
    cfg.echo_canceller.mobile_mode = false;
    cfg.echo_canceller.enforce_high_pass_filtering = hpf_;
    cfg.high_pass_filter.enabled = hpf_;
    cfg.noise_suppression.enabled = false;
    cfg.gain_controller1.enabled = false;
    cfg.gain_controller2.enabled = false;
    apm_ = webrtc::AudioProcessingBuilder().SetConfig(cfg).Create();
    if (!apm_) throw std::runtime_error("webrtc APM create failed");
    webrtc::ProcessingConfig pc;
    pc.input_stream() = webrtc::StreamConfig(fs_, size_t(C_));
    pc.output_stream() = webrtc::StreamConfig(fs_, size_t(C_));
    pc.reverse_input_stream() = webrtc::StreamConfig(fs_, size_t(R_));
    pc.reverse_output_stream() = webrtc::StreamConfig(fs_, size_t(R_));
    if (apm_->Initialize(pc) != webrtc::AudioProcessing::kNoError) throw std::runtime_error("APM Initialize failed");
  }
  rtc::scoped_refptr<webrtc::AudioProcessing> apm_;
  int fs_ = 0, C_ = 0, R_ = 0, block_ = 0, delay_ms_ = 0, latency_ = 0;
  bool hpf_ = true;
  long errors_ = 0, rebuilds_ = 0;
  std::vector<float> ref_;
  std::vector<float*> rptr_, cptr_;
};

std::unique_ptr<Aec> make_webrtc_aec3() { return std::make_unique<WebrtcAec3>(); }

}  // namespace mapoc
