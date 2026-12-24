// Render alignment front end for the AEC (host side): a variable delay line on the render reference, driven by the
// streaming bulk-delay estimator (kernels/aec_delay.h) or by a fixed, calibrated delay.
//   mode stream: delay = max(0, estimate - headroom), updated only when the estimator relocks; the host resets the
//                AEC on every change (its filter was adapted to the old alignment).
//   mode fixed:  delay = fixed_ms (a per-device calibration, e.g. measured once with a probe); no estimator.
// The estimator sees the raw (undelayed) render and the reference mic before any processing. Before the first lock
// the render passes with init_ms delay (default 0), as in an unaligned run.
// Params (aux line "ref_align <mode> k=v,.."): max_ms 500, headroom_ms (default: one block + 2 ms), init_ms 0,
// fixed_ms, and the kernel's bands, fmin, fmax, tau_s, mean_tau_s, thr, hold_s, min_step, act_db.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/audio.h"
#include "kernels/aec_delay.h"

namespace mapoc {

class RenderAligner {
 public:
  bool enabled() const { return mode_ != Mode::Off; }

  void init(const std::string& mode, const Params& p, int fs, int block, int channels) {
    if (mode == "stream") mode_ = Mode::Stream;
    else if (mode == "fixed") mode_ = Mode::Fixed;
    else throw std::invalid_argument("ref_align: mode must be stream|fixed");
    fs_ = fs;
    block_ = block;
    R_ = channels;
    const double ms = double(fs) / 1000.0;
    headroom_ = int(std::lround(p.num("headroom_ms", 1000.0 * block / fs + 2.0) * ms));
    const double max_ms = p.num("max_ms", 500.0);
    if (mode_ == Mode::Fixed) {
      delay_ = int(std::lround(p.num("fixed_ms", -1.0) * ms));
      if (delay_ < 0) throw std::invalid_argument("ref_align fixed: needs fixed_ms >= 0");
    } else {
      dly_est_default_cfg(&cfg_, fs, block);
      cfg_.max_delay_ms = float(max_ms);
      cfg_.bands = int(p.num("bands", cfg_.bands));
      cfg_.fmin_hz = float(p.num("fmin", cfg_.fmin_hz));
      cfg_.fmax_hz = float(p.num("fmax", cfg_.fmax_hz));
      cfg_.tau_s = float(p.num("tau_s", cfg_.tau_s));
      cfg_.mean_tau_s = float(p.num("mean_tau_s", cfg_.mean_tau_s));
      cfg_.thr = float(p.num("thr", cfg_.thr));
      cfg_.hold_s = float(p.num("hold_s", cfg_.hold_s));
      cfg_.min_step = int(p.num("min_step", cfg_.min_step));
      cfg_.act_db = float(p.num("act_db", cfg_.act_db));
      const size_t sz = dly_est_mem_size(&cfg_);
      if (!sz) throw std::invalid_argument("ref_align: invalid estimator configuration");
      mem_.assign(sz, 0);
      st_ = dly_est_init(mem_.data(), sz, &cfg_);
      if (!st_) throw std::runtime_error("dly_est_init failed");
      delay_ = int(std::lround(p.num("init_ms", 0.0) * ms));
    }
    const int cap = std::max(delay_, int(std::lround(max_ms * ms))) + block;
    ring_.resize(std::max(R_, 1), cap);
    ring_.zero();
    out_.resize(std::max(R_, 1), block);
    mix_.assign(size_t(block), 0.f);
  }

  // One block: returns the delayed render view (R x block). changed() is true if the delay moved in this block.
  AudioView process(const float* capture_ref_mic, const AudioView& render) {
    const int cap = ring_.frames();
    for (int r = 0; r < R_; ++r) {
      const float* x = render.ch(r);
      float* rg = ring_.ch(r);
      for (int n = 0; n < block_; ++n) rg[(wpos_ + n) % cap] = x[n];
    }
    changed_ = false;
    if (mode_ == Mode::Stream) {
      // the estimator sees the sum of the render channels (one loudspeaker feed per channel)
      for (int n = 0; n < block_; ++n) {
        float s = 0.f;
        for (int r = 0; r < R_; ++r) s += render.ch(r)[n];
        mix_[size_t(n)] = s;
      }
      if (dly_est_process(st_, mix_.data(), capture_ref_mic)) {
        const int d = std::max(0, dly_est_delay(st_) - headroom_);
        if (d != delay_) {
          delay_ = d;
          changed_ = true;
          changes_++;
          history_.push_back({blocks_, d});
        }
        if (first_lock_block_ < 0) {
          first_lock_block_ = blocks_;
          est_at_lock_ = dly_est_delay(st_);
          if (!changed_) history_.push_back({blocks_, delay_});
        }
      }
    }
    // read `block` samples ending delay_ samples before the newest one
    const int start = wpos_ - delay_;
    for (int r = 0; r < R_; ++r) {
      const float* rg = ring_.ch(r);
      float* o = out_.ch(r);
      for (int n = 0; n < block_; ++n) o[n] = rg[((start + n) % cap + cap) % cap];
    }
    wpos_ = (wpos_ + block_) % cap;
    blocks_++;
    return AudioView{out_.ch(0), R_, block_, block_};
  }

  bool changed() const { return changed_; }
  int delay() const { return delay_; }

  std::string stats_json() const {
    std::string h = "[";
    for (size_t i = 0; i < history_.size(); ++i)
      h += (i ? "," : "") + std::string("[") + std::to_string(history_[i].first) + "," + std::to_string(history_[i].second) + "]";
    h += "]";
    std::string j = "\"ref_align\":{\"mode\":\"" + std::string(mode_ == Mode::Stream ? "stream" : "fixed") +
                    "\",\"delay_samples\":" + std::to_string(delay_) + ",\"headroom_samples\":" + std::to_string(headroom_);
    if (mode_ == Mode::Stream)
      j += ",\"estimate_samples\":" + std::to_string(dly_est_delay(st_)) + ",\"locked\":" +
           std::to_string(dly_est_locked(st_)) + ",\"first_lock_block\":" + std::to_string(first_lock_block_) +
           ",\"estimate_at_first_lock\":" + std::to_string(est_at_lock_) + ",\"changes\":" + std::to_string(changes_) +
           ",\"peak\":" + std::to_string(dly_est_peak(st_)) + ",\"history\":" + h;
    return j + "}";
  }

 private:
  enum class Mode { Off, Stream, Fixed };
  Mode mode_ = Mode::Off;
  int fs_ = 0, block_ = 0, R_ = 0, headroom_ = 0, delay_ = 0, wpos_ = 0;
  dly_est_cfg cfg_{};
  std::vector<unsigned char> mem_;
  dly_est* st_ = nullptr;
  AudioBuf ring_, out_;
  std::vector<float> mix_;
  bool changed_ = false;
  long blocks_ = 0, changes_ = 0, first_lock_block_ = -1;
  int est_at_lock_ = 0;
  std::vector<std::pair<long, int>> history_;  // block, applied delay
};

}  // namespace mapoc
