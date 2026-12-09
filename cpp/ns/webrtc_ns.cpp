// Host wrapper: WebRTC APM noise suppression only (webrtc-audio-processing v2.1, freedesktop build of the
// upstream modules/audio_processing). HPF / AGC / AEC / transient suppression off. 10 ms frames, float API.
// Level: low | moderate | high | very_high. Each channel gets its own APM instance so that multichannel
// NS is genuinely per channel (APM would otherwise downmix the capture to mono when no AEC is active).
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/module.h"
#include "modules/audio_processing/include/audio_processing.h"

namespace mapoc {

class WebrtcNs : public NoiseSuppressor {
 public:
  std::string name() const override { return "webrtc_ns"; }
  void prepare(const StreamInfo& s, const Params& p) override {
    fs_ = s.fs;
    block_ = s.fs / 100;
    // measured output alignment (tests/cpp/test_modules.cpp): 16 kHz 96 samples (256-point analysis, 160 hop),
    // 48 kHz 334 samples (3-band split + 3 x 96); other rates need an explicit "latency" parameter.
    const int def = s.fs == 16000 ? 96 : s.fs == 48000 ? 334 : -1;
    latency_ = int(p.num("latency", def));
    if (latency_ < 0) throw std::invalid_argument("webrtc_ns: no measured latency for this fs; pass latency=<samples>");
    const std::string lv = p.str("level", "moderate");
    using NS = webrtc::AudioProcessing::Config::NoiseSuppression;
    level_ = lv == "low" ? NS::kLow : lv == "high" ? NS::kHigh : lv == "very_high" ? NS::kVeryHigh : NS::kModerate;
    const int C = std::max(1, s.num_mics);
    apm_.clear();
    for (int c = 0; c < C; ++c) apm_.push_back(create());
  }
  void reset() override {
    const size_t C = apm_.size();
    apm_.clear();
    for (size_t c = 0; c < C; ++c) apm_.push_back(create());
  }
  int block_samples() const override { return block_; }
  int latency_samples() const override { return latency_; }
  std::string stats_json() const override { return "\"errors\":" + std::to_string(errors_); }
  void process(AudioView io, FrameCtx&) override {
    webrtc::StreamConfig sc(fs_, 1);
    for (int c = 0; c < io.channels; ++c) {
      float* ch = io.ch(c);
      if (apm_[size_t(c)]->ProcessStream(&ch, sc, sc, &ch) != webrtc::AudioProcessing::kNoError) ++errors_;
    }
  }

 private:
  rtc::scoped_refptr<webrtc::AudioProcessing> create() {
    webrtc::AudioProcessing::Config cfg;
    cfg.high_pass_filter.enabled = false;
    cfg.echo_canceller.enabled = false;
    cfg.gain_controller1.enabled = false;
    cfg.gain_controller2.enabled = false;
    cfg.noise_suppression.enabled = true;
    cfg.noise_suppression.level = level_;
    auto apm = webrtc::AudioProcessingBuilder().SetConfig(cfg).Create();
    if (!apm) throw std::runtime_error("webrtc APM create failed");
    return apm;
  }
  int fs_ = 0, block_ = 0, latency_ = 0;
  long errors_ = 0;
  webrtc::AudioProcessing::Config::NoiseSuppression::Level level_{};
  std::vector<rtc::scoped_refptr<webrtc::AudioProcessing>> apm_;
};

std::unique_ptr<NoiseSuppressor> make_webrtc_ns() { return std::make_unique<WebrtcNs>(); }

}  // namespace mapoc
