// Capture / render sources: the E2E seam (architecture v2 §5). Phase 2 adds AlsaCaptureSource and
// AlsaLoopbackRefSource behind the same interfaces; algorithms only ever see AudioView blocks.
#pragma once
#include <cstdint>
#include <memory>
#include <string>

#include "core/audio.h"
#include "core/wav_io.h"

namespace mapoc {

enum class BlockStatus { Ok, Eof, Underrun, Discontinuity };

struct BlockInfo {
  int64_t first_sample = 0;  // position of the block's first sample in this stream
  int64_t timestamp_ns = 0;  // in this stream's clock domain
  int clock_domain = 0;      // files: 0; ALSA capture / loopback may differ
  int valid_frames = 0;      // < requested at EOF / underrun (rest zero-filled)
  BlockStatus status = BlockStatus::Ok;
};

struct CaptureSource {
  virtual ~CaptureSource() = default;
  virtual int fs() const = 0;
  virtual int channels() const = 0;
  virtual BlockInfo read(AudioView out) = 0;  // fills out.frames samples per channel
};

struct RefSource {
  virtual ~RefSource() = default;
  virtual int channels() const = 0;  // R
  virtual BlockInfo read(AudioView out) = 0;
};

// File-backed source for both roles. Optional channel subset; optional simulated gaps (tests).
class WavSource : public CaptureSource, public RefSource {
 public:
  explicit WavSource(const std::string& path) : w_(read_wav(path)) {}
  int fs() const override { return w_.fs; }
  int channels() const override { return w_.channels; }
  int64_t length() const { return w_.frames; }
  BlockInfo read(AudioView out) override;
  // Test hook: samples in [gap_begin, gap_end) are reported as Underrun (not delivered).
  void simulate_gap(int64_t b, int64_t e) { gap_b_ = b; gap_e_ = e; }
  // Alignment (front-end bulk delay): the stream starts `d` samples late (d zeros first). Call before reading.
  void delay_by(int64_t d) { pos_ = -d; }

 private:
  WavData w_;
  int64_t pos_ = 0, gap_b_ = -1, gap_e_ = -1;
};

}  // namespace mapoc
