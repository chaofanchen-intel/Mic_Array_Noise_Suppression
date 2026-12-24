// Fixed integer delay for block processing: a ring buffer sized once in init(), so process() never allocates and
// costs O(block) whatever the delay (the previous vector insert/erase form moved the whole delay line every block).
#pragma once
#include <algorithm>
#include <vector>

namespace mapoc {

class DelayLine {
 public:
  void init(int delay) {
    delay_ = std::max(delay, 0);
    buf_.assign(size_t(delay_), 0.f);
    pos_ = 0;
  }
  void reset() {
    std::fill(buf_.begin(), buf_.end(), 0.f);
    pos_ = 0;
  }
  int delay() const { return delay_; }
  // out[n] = in[n - delay] (zeros before the start); in and out may alias
  void process(const float* in, float* out, int n) {
    if (delay_ == 0) {
      if (out != in) std::copy(in, in + n, out);
      return;
    }
    for (int i = 0; i < n; ++i) {   // the delayed sample leaves the ring before the new one takes its slot
      const float x = in[i];
      out[i] = buf_[size_t(pos_)];
      buf_[size_t(pos_)] = x;
      if (++pos_ == delay_) pos_ = 0;
    }
  }

 private:
  std::vector<float> buf_;
  int delay_ = 0, pos_ = 0;
};

}  // namespace mapoc
