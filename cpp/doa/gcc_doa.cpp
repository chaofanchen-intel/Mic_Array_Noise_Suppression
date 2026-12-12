// Host wrapper: DoaEstimator -> kernels/doa_gcc.h. Types: srp_phat | gcc_phat.
// Writes one estimate into ctx.doa every `update_ms` (ctx.doa left empty on other blocks, and while the tracker
// has no track). Params: kernel fields by name (track=0, gate_db=0 -> the untracked per-update estimate).
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/module.h"
#include "kernels/doa_gcc.h"

namespace mapoc {

class GccDoa : public DoaEstimator {
 public:
  explicit GccDoa(int method) : method_(method) {}
  std::string name() const override { return method_ == DOA_SRP_PHAT ? "srp_phat" : "gcc_phat"; }
  void prepare(const StreamInfo& s, const Params& p) override {
    if (!s.geometry || int(s.geometry->mic_xyz_m.size()) != s.num_mics)
      throw std::invalid_argument(name() + ": needs array geometry for all M mics");
    if (s.num_mics > DOA_MAX_MICS) throw std::invalid_argument(name() + ": too many mics");
    doa_gcc_cfg c;
    doa_gcc_default_cfg(&c, s.fs, s.hop, s.num_mics, method_);
    for (int m = 0; m < s.num_mics; ++m)
      for (int a = 0; a < 3; ++a) c.mic_xyz[m][a] = s.geometry->mic_xyz_m[size_t(m)][size_t(a)];
    c.f_lo_hz = float(p.num("f_lo_hz", c.f_lo_hz));
    c.f_hi_hz = float(std::min(p.num("f_hi_hz", c.f_hi_hz), 0.5 * s.fs));
    c.avg_tau_s = float(p.num("avg_tau_s", c.avg_tau_s));
    c.update_frames = std::max(1, int(std::lround(p.num("update_ms", 100) * s.fs / 1000.0 / s.hop)));
    c.interp = int(p.num("interp", c.interp));
    c.az_step_deg = float(p.num("az_step_deg", c.az_step_deg));
    c.el_min_deg = float(p.num("el_min_deg", c.el_min_deg));
    c.el_max_deg = float(p.num("el_max_deg", c.el_max_deg));
    c.el_step_deg = float(p.num("el_step_deg", c.el_step_deg));
    c.gate_db = float(p.num("gate_db", c.gate_db));
    c.track = int(p.num("track", c.track));
    c.track_gate_deg = float(p.num("track_gate_deg", c.track_gate_deg));
    c.track_peak_ratio = float(p.num("track_peak_ratio", c.track_peak_ratio));
    c.track_smooth = float(p.num("track_smooth", c.track_smooth));
    c.track_confirm = int(p.num("track_confirm", c.track_confirm));
    c.track_hold = int(p.num("track_hold", c.track_hold));
    c.track_peaks = int(p.num("track_peaks", c.track_peaks));
    cfg_ = c;
    const size_t sz = doa_gcc_mem_size(&c);
    if (!sz) throw std::invalid_argument(name() + ": invalid configuration");
    mem_.assign(sz, std::byte{0});
    st_ = doa_gcc_init(mem_.data(), sz, &c);
    if (!st_) throw std::runtime_error(name() + ": init failed");
    ptr_.resize(size_t(s.num_mics));
  }
  void reset() override { doa_gcc_reset(st_); }
  int block_samples() const override { return cfg_.hop; }
  int latency_samples() const override { return 0; }
  std::string stats_json() const override { return "\"kernel_bytes\":" + std::to_string(mem_.size()); }
  void process(const AudioView& mic, FrameCtx& ctx) override {
    for (int m = 0; m < mic.channels; ++m) ptr_[size_t(m)] = mic.ch(m);
    doa_est e;
    if (doa_gcc_process(st_, ptr_.data(), &e) && e.valid) ctx.doa.push_back({e.az_deg, e.el_deg, e.conf});
  }

 private:
  int method_;
  doa_gcc_cfg cfg_{};
  std::vector<std::byte> mem_;
  doa_gcc* st_ = nullptr;
  std::vector<const float*> ptr_;
};

std::unique_ptr<DoaEstimator> make_gcc_doa(const std::string& type) {
  if (type == "srp_phat") return std::make_unique<GccDoa>(DOA_SRP_PHAT);
  if (type == "gcc_phat") return std::make_unique<GccDoa>(DOA_GCC_PHAT);
  return nullptr;
}

}  // namespace mapoc
