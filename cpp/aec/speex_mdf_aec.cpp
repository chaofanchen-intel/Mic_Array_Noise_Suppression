// Host wrapper: SpeexDSP 1.2.1 multichannel MDF AEC (speex_echo_state_init_mc(frame, filter, M, R)).
// For C=1, R=1 this is exactly the native mono API: speex_echo_state_init() is init_mc(frame, filter, 1, 1) in mdf.c.
// Architecture §5.1 rules implemented here:
//   * synchronous speex_echo_cancellation() (not the playback/capture API with its implicit 2-frame delay);
//   * planar float32 -> interleaved PCM16 with saturation (clipped samples counted);
//   * reset() rebuilds the instance (upstream speex_echo_state_reset() does not clear the multichannel
//     state; our build also carries patches/speexdsp-1.2.1-mc-reset.patch for the library-internal reset);
//   * the library's internal sanity reset / zeroing acts on the WHOLE instance (all C mics): we count
//     blocks where every output channel is exactly zero while the input is not ("zeroed_blocks").
// SpeexDSP's adaptation statistics are shared across mics -> this is "M->M per-mic AEC with shared control",
// not joint AEC (report §5.4(0)). echo_estimate() unsupported; not linear-subtractive (residual includes
// the library's internal pre-emphasis/DC notch path).
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/module.h"
#include "speex/speex_echo.h"

namespace mapoc {

class SpeexMdfAec : public Aec {
 public:
  ~SpeexMdfAec() override { if (st_) speex_echo_state_destroy(st_); }
  std::string name() const override { return "speex_mdf"; }
  void prepare(const StreamInfo& s, const Params& p) override {
    if (s.num_refs < 1) throw std::invalid_argument("speex_mdf: needs R >= 1");
    fs_ = s.fs; C_ = s.num_mics; R_ = s.num_refs;
    block_ = int(std::lround(p.num("frame_ms", 10) * s.fs / 1000.0));
    filter_ = int(std::lround(p.num("filter_ms", 200) * s.fs / 1000.0));
    rec_.assign(size_t(block_) * C_, 0);
    play_.assign(size_t(block_) * R_, 0);
    out_.assign(size_t(block_) * C_, 0);
    ref_.assign(size_t(block_) * R_, 0.f);
    build();
  }
  void reset() override { build(); ++rebuilds_; }
  int block_samples() const override { return block_; }
  int latency_samples() const override { return 0; }
  std::string stats_json() const override {
    return "\"zeroed_blocks\":" + std::to_string(zeroed_) + ",\"clipped_samples\":" + std::to_string(clipped_) +
           ",\"rebuilds\":" + std::to_string(rebuilds_) + ",\"effective_C\":" + std::to_string(C_) +
           ",\"effective_R\":" + std::to_string(R_) + ",\"filter_samples\":" + std::to_string(filter_);
  }
  void push_render(const AudioView& ref) override {
    for (int r = 0; r < R_; ++r) std::copy(ref.ch(r), ref.ch(r) + block_, ref_.begin() + size_t(r) * block_);
  }
  void process_capture(AudioView mic, FrameCtx&) override {
    for (int n = 0; n < block_; ++n) {
      for (int c = 0; c < C_; ++c) rec_[size_t(n) * C_ + c] = to16(mic.ch(c)[n]);
      for (int r = 0; r < R_; ++r) play_[size_t(n) * R_ + r] = to16(ref_[size_t(r) * block_ + n]);
    }
    speex_echo_cancellation(st_, rec_.data(), play_.data(), out_.data());
    bool all_zero = true, in_zero = true;
    for (size_t i = 0; i < out_.size(); ++i) { all_zero &= out_[i] == 0; in_zero &= rec_[i] == 0; }
    if (all_zero && !in_zero) ++zeroed_;
    for (int n = 0; n < block_; ++n)
      for (int c = 0; c < C_; ++c) mic.ch(c)[n] = float(out_[size_t(n) * C_ + c]) / 32768.f;
  }

 private:
  spx_int16_t to16(float x) {
    const float v = std::round(x * 32768.f);
    if (v > 32767.f || v < -32768.f) ++clipped_;
    return spx_int16_t(std::clamp(v, -32768.f, 32767.f));
  }
  void build() {
    if (st_) speex_echo_state_destroy(st_);
    st_ = speex_echo_state_init_mc(block_, filter_, C_, R_);
    if (!st_) throw std::runtime_error("speex_echo_state_init_mc failed");
    int fs = fs_;
    speex_echo_ctl(st_, SPEEX_ECHO_SET_SAMPLING_RATE, &fs);
  }
  SpeexEchoState* st_ = nullptr;
  int fs_ = 0, C_ = 0, R_ = 0, block_ = 0, filter_ = 0;
  long zeroed_ = 0, clipped_ = 0, rebuilds_ = 0;
  std::vector<spx_int16_t> rec_, play_, out_;
  std::vector<float> ref_;
};

std::unique_ptr<Aec> make_speex_mdf_aec() { return std::make_unique<SpeexMdfAec>(); }

}  // namespace mapoc
