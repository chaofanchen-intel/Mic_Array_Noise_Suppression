// Mono block adapter: runs a stage with native block Bn inside a stream that moves in blocks of B.
// Input is queued until Bn samples are there; the stage output is queued and B samples are taken per outer block.
// The output queue starts with D = Bn - gcd(Bn, B) zeros (0 if Bn == B), the smallest delay for which B samples are
// always available (same rule as the mask-MVDR NS path, cpp/bf/mvdr_bf.cpp). Total added latency: D.
#pragma once
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace mapoc {

class MonoBlockAdapter {
 public:
  void init(int outer, int inner) {
    B_ = outer;
    Bn_ = inner > 0 ? inner : outer;
    D_ = Bn_ == B_ ? 0 : Bn_ - std::gcd(Bn_, B_);
    reset();
  }
  void reset() {   // capacities reserved here, so process() never allocates
    in_.clear();
    in_.reserve(size_t(Bn_ + B_));
    out_.assign(size_t(D_), 0.f);
    out_.reserve(size_t(D_ + Bn_ + B_));
    buf_.assign(size_t(Bn_), 0.f);
  }
  int delay() const { return D_; }
  // x: B samples, replaced in place by B delayed output samples; fn processes Bn samples in place
  template <class Fn>   // fn(float* samples, int n); a template, not std::function, so no call can allocate
  void process(float* x, Fn&& fn) {
    if (Bn_ == B_) { fn(x, B_); return; }
    in_.insert(in_.end(), x, x + B_);
    size_t pos = 0;
    while (in_.size() - pos >= size_t(Bn_)) {
      std::copy(in_.begin() + long(pos), in_.begin() + long(pos) + Bn_, buf_.begin());
      pos += size_t(Bn_);
      fn(buf_.data(), Bn_);
      out_.insert(out_.end(), buf_.begin(), buf_.end());
    }
    in_.erase(in_.begin(), in_.begin() + long(pos));
    if (out_.size() < size_t(B_)) throw std::logic_error("MonoBlockAdapter: output underrun");
    std::copy(out_.begin(), out_.begin() + B_, x);
    out_.erase(out_.begin(), out_.begin() + B_);
  }

 private:
  int B_ = 0, Bn_ = 0, D_ = 0;
  std::vector<float> in_, out_, buf_;
};

}  // namespace mapoc
