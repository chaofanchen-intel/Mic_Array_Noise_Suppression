#include "io/sources.h"

#include <algorithm>
#include <cstring>

namespace mapoc {

BlockInfo WavSource::read(AudioView out) {
  BlockInfo bi;
  bi.first_sample = pos_;
  bi.timestamp_ns = w_.fs ? pos_ * 1000000000LL / w_.fs : 0;
  const int lead = int(std::clamp<int64_t>(-pos_, 0, out.frames));   // leading zeros of a delayed stream
  const int64_t p0 = pos_ + lead;
  const int64_t avail = std::max<int64_t>(0, w_.frames - p0);
  const int n = int(std::min<int64_t>(out.frames - lead, avail));
  const int ch = std::min(out.channels, w_.channels);
  for (int c = 0; c < out.channels; ++c) {
    float* dst = out.ch(c);
    std::fill(dst, dst + lead, 0.f);
    if (c < ch && n > 0) std::memcpy(dst + lead, w_.ch(c) + p0, size_t(n) * sizeof(float));
    std::fill(dst + lead + std::max(n, 0), dst + out.frames, 0.f);
  }
  const int n_valid = lead + std::max(n, 0);
  bi.valid_frames = n_valid;
  bi.status = n_valid < out.frames ? BlockStatus::Eof : BlockStatus::Ok;
  if (gap_b_ >= 0 && pos_ < gap_e_ && pos_ + out.frames > gap_b_) {
    for (int c = 0; c < out.channels; ++c) std::fill(out.ch(c), out.ch(c) + out.frames, 0.f);
    bi.status = BlockStatus::Underrun;
    bi.valid_frames = 0;
  }
  pos_ += out.frames;
  return bi;
}

}  // namespace mapoc
