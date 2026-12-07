#include "io/sources.h"

#include <algorithm>
#include <cstring>

namespace mapoc {

BlockInfo WavSource::read(AudioView out) {
  BlockInfo bi;
  bi.first_sample = pos_;
  bi.timestamp_ns = w_.fs ? pos_ * 1000000000LL / w_.fs : 0;
  const int64_t avail = std::max<int64_t>(0, w_.frames - pos_);
  const int n = int(std::min<int64_t>(out.frames, avail));
  const int ch = std::min(out.channels, w_.channels);
  for (int c = 0; c < out.channels; ++c) {
    float* dst = out.ch(c);
    if (c < ch && n > 0) std::memcpy(dst, w_.ch(c) + pos_, size_t(n) * sizeof(float));
    std::fill(dst + std::max(n, 0), dst + out.frames, 0.f);
  }
  bi.valid_frames = n;
  bi.status = n < out.frames ? BlockStatus::Eof : BlockStatus::Ok;
  if (gap_b_ >= 0 && pos_ < gap_e_ && pos_ + out.frames > gap_b_) {
    for (int c = 0; c < out.channels; ++c) std::fill(out.ch(c), out.ch(c) + out.frames, 0.f);
    bi.status = BlockStatus::Underrun;
    bi.valid_frames = 0;
  }
  pos_ += out.frames;
  return bi;
}

}  // namespace mapoc
