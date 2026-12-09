// Host wrapper: Beamformer -> kernels/bf_mvdr.h. Types: das | sd (superdirective) | mpdr (mixture covariance) |
// mvdr (noise covariance, steered) | mvdr_souden / mvdr_rtf (noise + mixture covariance, steering-free).
// Params: noise_cov = spp (default, MCRA speech presence) | oracle (true noise fed via push_noise(), upper bound). Steering from ctx.oracle_doa (oracle, only
// for data with verified source positions) or the first ctx.doa entry (estimated). Shadow streams reuse
// the weights of the last process() call with their own STFT state (report §6.1.2).
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/module.h"
#include "kernels/bf_mvdr.h"
#include "kernels/kstft.h"

namespace mapoc {

class MvdrBf : public Beamformer {
 public:
  explicit MvdrBf(int method) : method_(method) {}
  std::string name() const override {
    switch (method_) {
      case BF_DAS: return "das";
      case BF_SD: return "sd";
      case BF_MPDR: return "mpdr";
      case BF_MVDR: return "mvdr";
      case BF_MVDR_RTF: return "mvdr_rtf";
      default: return "mvdr_souden";
    }
  }
  void prepare(const StreamInfo& s, const Params& p) override {
    if (!s.geometry || int(s.geometry->mic_xyz_m.size()) != s.num_mics)
      throw std::invalid_argument(name() + ": needs array geometry for all M mics");
    if (s.num_mics > BF_MAX_MICS) throw std::invalid_argument(name() + ": too many mics");
    bf_cfg c;
    bf_default_cfg(&c, s.fs, s.hop, s.num_mics, method_);
    for (int m = 0; m < s.num_mics; ++m)
      for (int a = 0; a < 3; ++a) c.mic_xyz[m][a] = s.geometry->mic_xyz_m[size_t(m)][size_t(a)];
    c.ref_mic = int(p.num("ref_mic", 0));
    c.cov_tau_s = float(p.num("cov_tau_s", c.cov_tau_s));
    c.loading = float(p.num("loading", c.loading));
    c.w_update = int(p.num("w_update", c.w_update));
    c.sd_mu = float(p.num("sd_mu", c.sd_mu));
    c.wng_min_db = float(p.num("wng_min_db", c.wng_min_db));
    c.noise_tau_s = float(p.num("noise_tau_s", c.noise_tau_s));
    c.spp_delta = float(p.num("spp_delta", c.spp_delta));
    c.min_win_s = float(p.num("min_win_s", c.min_win_s));
    c.init_s = float(p.num("init_s", c.init_s));
    c.rtf_iters = int(p.num("rtf_iters", c.rtf_iters));
    c.rtf_min_lambda = float(p.num("rtf_min_lambda", c.rtf_min_lambda));
    const std::string nc = p.str("noise_cov", "spp");
    if (nc != "spp" && nc != "oracle") throw std::invalid_argument(name() + ": noise_cov must be spp | oracle");
    c.noise_mode = nc == "oracle" ? BF_NOISE_ORACLE : BF_NOISE_SPP;
    cfg_ = c;
    const size_t sz = bf_mem_size(&c);
    if (!sz) throw std::invalid_argument(name() + ": invalid configuration");
    mem_.assign(sz, std::byte{0});
    st_ = bf_init(mem_.data(), sz, &c);
    if (!st_) throw std::runtime_error(name() + ": init failed");
    ptr_.resize(size_t(s.num_mics));
    nptr_.resize(size_t(s.num_mics));
    const int n_sh = int(p.num("shadows", 0));
    const size_t ssz = kstft_mem_size(s.hop);
    sh_mem_.assign(size_t(n_sh) * (s.num_mics + 1), std::vector<std::byte>(ssz));
    sh_.assign(sh_mem_.size(), nullptr);
    for (size_t i = 0; i < sh_.size(); ++i) sh_[i] = kstft_init(s.hop, sh_mem_[i].data(), ssz);
    const int K = s.hop + 1;
    Xs_.assign(size_t(s.num_mics) * K, kcpx{0, 0});
    Ys_.assign(size_t(K), kcpx{0, 0});
  }
  void reset() override {
    bf_reset(st_);
    for (auto* x : sh_) kstft_reset(x);
  }
  int block_samples() const override { return cfg_.hop; }
  int latency_samples() const override { return cfg_.hop; }
  bool supports_shadow() const override { return true; }
  bool wants_oracle_noise() const override {
    return cfg_.noise_mode == BF_NOISE_ORACLE && (method_ == BF_MVDR || method_ == BF_MVDR_SOUDEN || method_ == BF_MVDR_RTF);
  }
  void push_noise(const AudioView& noise) override {
    for (int m = 0; m < noise.channels; ++m) nptr_[size_t(m)] = noise.ch(m);
    bf_push_noise(st_, nptr_.data());
  }
  float mean_wng_db() const override { return bf_mean_wng_db(st_); }
  std::string stats_json() const override {
    return "\"kernel_bytes\":" + std::to_string(mem_.size()) + ",\"mean_wng_db\":" + std::to_string(bf_mean_wng_db(st_)) +
           ",\"steer_missing_blocks\":" + std::to_string(no_steer_) + ",\"mean_spp\":" + std::to_string(bf_mean_spp(st_)) +
           ",\"fallback_bins\":" + std::to_string(bf_fallbacks(st_)) +
           ",\"noise_cov\":\"" + (cfg_.noise_mode == BF_NOISE_ORACLE ? "oracle" : "spp") + "\"";
  }
  void process(const AudioView& mic, AudioView out, FrameCtx& ctx) override {
    if (ctx.oracle_doa) bf_set_steer(st_, ctx.oracle_doa->az_deg, ctx.oracle_doa->el_deg);
    else if (!ctx.doa.empty()) bf_set_steer(st_, ctx.doa[0].az_deg, ctx.doa[0].el_deg);
    else ++no_steer_;   // keeps the previous direction
    for (int m = 0; m < mic.channels; ++m) ptr_[size_t(m)] = mic.ch(m);
    bf_process(st_, ptr_.data(), out.ch(0));
  }
  void process_shadow(int idx, const AudioView& in, AudioView out) override {
    const int M = cfg_.num_mics, K = cfg_.hop + 1;
    for (int m = 0; m < M; ++m) kstft_analyze(sh_[size_t(idx) * (M + 1) + m], in.ch(m), Xs_.data() + size_t(m) * K);
    bf_apply_weights(st_, Xs_.data(), Ys_.data());
    kstft_synthesize(sh_[size_t(idx) * (M + 1) + M], Ys_.data(), out.ch(0));
  }

 private:
  int method_;
  bf_cfg cfg_{};
  std::vector<std::byte> mem_;
  bf_mvdr* st_ = nullptr;
  std::vector<const float*> ptr_, nptr_;
  std::vector<std::vector<std::byte>> sh_mem_;
  std::vector<kstft*> sh_;
  std::vector<kcpx> Xs_, Ys_;
  long no_steer_ = 0;
};

std::unique_ptr<Beamformer> make_mvdr_bf(const std::string& type) {
  if (type == "das") return std::make_unique<MvdrBf>(BF_DAS);
  if (type == "sd") return std::make_unique<MvdrBf>(BF_SD);
  if (type == "mpdr") return std::make_unique<MvdrBf>(BF_MPDR);
  if (type == "mvdr") return std::make_unique<MvdrBf>(BF_MVDR);
  if (type == "mvdr_souden") return std::make_unique<MvdrBf>(BF_MVDR_SOUDEN);
  if (type == "mvdr_rtf") return std::make_unique<MvdrBf>(BF_MVDR_RTF);
  return nullptr;
}

}  // namespace mapoc
