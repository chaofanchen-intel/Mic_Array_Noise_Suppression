// Host wrapper: Beamformer -> kernels/bf_mvdr.h. Types: das | sd (superdirective) | mpdr (mixture covariance) |
// mvdr (noise covariance, steered) | mvdr_souden / mvdr_rtf / gev (noise + mixture covariance, steering-free).
// Params: noise_cov = spp (default, MCRA speech presence) | oracle (true noise fed via push_noise(), upper bound)
//         | mask (mask-MVDR, NS/BF hybrid): a single-channel NS (mask_ns = gtcrn | denseunet_ll, any make_ns type)
//         runs on the undelayed ref mic; its output S^ and the ref mic X are analysed with the BF's own STFT and the
//         per-bin speech presence p = min(1, |S^| / |X|) drives the noise covariance (bf_push_mask). The mics (and
//         shadow streams) are delayed by D = L_ns + B_ns - gcd(B_ns, hop) so that S^ is always available ->
//         latency D + hop. mask_threads / mask_device are passed to the NS. Steering from ctx.oracle_doa (oracle, only
// for data with verified source positions) or the first ctx.doa entry (estimated). Shadow streams reuse
// the weights of the last process() call with their own STFT state (report §6.1.2).
#include <cmath>
#include <numeric>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/delay_line.h"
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
      case BF_GEV: return "gev";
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
    if (nc != "spp" && nc != "oracle" && nc != "mask")
      throw std::invalid_argument(name() + ": noise_cov must be spp | oracle | mask");
    c.noise_mode = nc == "oracle" ? BF_NOISE_ORACLE : nc == "mask" ? BF_NOISE_MASK : BF_NOISE_SPP;
    delay_ = 0;
    ns_pad_ = 0;
    mask_ns_.reset();
    if (c.noise_mode == BF_NOISE_MASK) {
      if (method_ != BF_MVDR && method_ != BF_MVDR_SOUDEN && method_ != BF_MVDR_RTF && method_ != BF_GEV)
        throw std::invalid_argument(name() + ": noise_cov=mask needs mvdr | mvdr_souden | mvdr_rtf | gev");
      mask_type_ = p.str("mask_ns", "gtcrn");
      mask_ns_ = make_ns(mask_type_);
      StreamInfo s1{s.fs, s.hop, 1, 0, nullptr};
      Params np;
      np.kv["threads"] = p.str("mask_threads", "1");
      np.kv["device"] = p.str("mask_device", "CPU");
      mask_ns_->prepare(s1, np);
      ns_block_ = mask_ns_->block_samples() > 0 ? mask_ns_->block_samples() : s.hop;
      const int L = mask_ns_->latency_samples();
      delay_ = L + ns_block_ - std::gcd(ns_block_, s.hop);
      ns_pad_ = delay_ - L;
      ns_buf_.assign(size_t(ns_block_), 0.f);
      const size_t ksz = kstft_mem_size(s.hop);
      mstft_mem_.assign(2, std::vector<std::byte>(ksz));
      for (int i = 0; i < 2; ++i) mstft_[i] = kstft_init(s.hop, mstft_mem_[size_t(i)].data(), ksz);
      Sm_.assign(size_t(s.hop + 1), kcpx{0, 0});
      Xm_.assign(size_t(s.hop + 1), kcpx{0, 0});
      pm_.assign(size_t(s.hop + 1), 0.f);
    }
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
    // delay lines: index 0 = mics, 1 + i = shadow stream i
    dl_.assign(size_t(1 + n_sh), std::vector<DelayLine>(size_t(s.num_mics)));
    dly_out_.assign(size_t(s.num_mics) * s.hop, 0.f);
    reset_delays();
  }
  void reset() override {
    bf_reset(st_);
    for (auto* x : sh_) kstft_reset(x);
    if (mask_ns_) {
      mask_ns_->reset();
      for (auto* x : mstft_) kstft_reset(x);
    }
    reset_delays();
  }
  int block_samples() const override { return cfg_.hop; }
  int latency_samples() const override { return cfg_.hop + delay_; }
  bool supports_shadow() const override { return true; }
  bool wants_oracle_noise() const override {
    return cfg_.noise_mode == BF_NOISE_ORACLE && (method_ == BF_MVDR || method_ == BF_MVDR_SOUDEN || method_ == BF_MVDR_RTF || method_ == BF_GEV);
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
           ",\"noise_cov\":\"" + (cfg_.noise_mode == BF_NOISE_ORACLE ? "oracle" : cfg_.noise_mode == BF_NOISE_MASK ? "mask" : "spp") +
           "\"" + (mask_ns_ ? ",\"mask_ns\":\"" + mask_type_ + "\",\"mask_delay_samples\":" + std::to_string(delay_) +
                                   ",\"mask_ns_stats\":{" + mask_ns_->stats_json() + "}" : std::string());
  }
  void process(const AudioView& mic, AudioView out, FrameCtx& ctx) override {
    front(mic, ctx);
    bf_process(st_, ptr_.data(), out.ch(0));
  }
  bool supports_spectral() const override { return true; }
  const float* process_spectral(const AudioView& mic, FrameCtx& ctx) override {
    front(mic, ctx);
    bf_analyze(st_, ptr_.data());
    return reinterpret_cast<const float*>(bf_beam_spectrum(st_));
  }
  const float* mic_spectrum(int m) const override { return reinterpret_cast<const float*>(bf_mic_spectrum(st_, m)); }
  void synthesize(const float* Y, AudioView out) override {
    bf_synthesize(st_, reinterpret_cast<const kcpx*>(Y), out.ch(0));
  }
  const float* shadow_spectral(int idx, const AudioView& in) override {
    shadow_analyze(idx, in);
    return reinterpret_cast<const float*>(Ys_.data());
  }
  const float* shadow_mic_spectrum(int /*idx*/, int m) const override {
    return reinterpret_cast<const float*>(Xs_.data() + size_t(m) * (cfg_.hop + 1));
  }
  void process_shadow(int idx, const AudioView& in, AudioView out) override {
    shadow_analyze(idx, in);
    kstft_synthesize(sh_[size_t(idx) * (cfg_.num_mics + 1) + cfg_.num_mics], Ys_.data(), out.ch(0));
  }

 private:
  // steering, and (mask-MVDR) the NS presence for this frame + the delayed mics; leaves the BF input in ptr_
  void front(const AudioView& mic, FrameCtx& ctx) {
    if (ctx.oracle_doa) bf_set_steer(st_, ctx.oracle_doa->az_deg, ctx.oracle_doa->el_deg);
    else if (!ctx.doa.empty()) bf_set_steer(st_, ctx.doa[0].az_deg, ctx.doa[0].el_deg);
    else ++no_steer_;   // keeps the previous direction
    if (!mask_ns_) {
      for (int m = 0; m < mic.channels; ++m) ptr_[size_t(m)] = mic.ch(m);
      return;
    }
    const int hop = cfg_.hop, K = hop + 1;
    // 1. NS on the undelayed ref mic, in its native blocks; output stream is pre-padded with ns_pad_ zeros
    const float* ref = mic.ch(cfg_.ref_mic);
    ns_in_.insert(ns_in_.end(), ref, ref + hop);
    FrameCtx nctx;
    while (int(ns_in_.size()) >= ns_block_) {
      std::copy(ns_in_.begin(), ns_in_.begin() + ns_block_, ns_buf_.begin());
      ns_in_.erase(ns_in_.begin(), ns_in_.begin() + ns_block_);
      AudioView v{ns_buf_.data(), 1, ns_block_, ns_block_};
      mask_ns_->process(v, nctx);
      ns_out_.insert(ns_out_.end(), ns_buf_.begin(), ns_buf_.end());
    }
    if (int(ns_out_.size()) < hop) throw std::logic_error("mask-MVDR: NS output not available (delay too short)");
    // 2. delayed mics
    delay_block(0, mic, dly_out_.data());
    for (int m = 0; m < mic.channels; ++m) ptr_[size_t(m)] = dly_out_.data() + size_t(m) * hop;
    // 3. presence from |S^| / |X_ref| in the BF STFT domain (both aligned to the delayed ref mic)
    kstft_analyze(mstft_[0], ns_out_.data(), Sm_.data());
    kstft_analyze(mstft_[1], ptr_[size_t(cfg_.ref_mic)], Xm_.data());
    ns_out_.erase(ns_out_.begin(), ns_out_.begin() + hop);
    for (int k = 0; k < K; ++k) {
      const float s2 = Sm_[size_t(k)].r * Sm_[size_t(k)].r + Sm_[size_t(k)].i * Sm_[size_t(k)].i;
      const float x2 = Xm_[size_t(k)].r * Xm_[size_t(k)].r + Xm_[size_t(k)].i * Xm_[size_t(k)].i;
      pm_[size_t(k)] = std::min(1.f, std::sqrt(s2 / (x2 + 1e-20f)));
    }
    bf_push_mask(st_, pm_.data());
  }
  // shadow stream idx: (delayed) per-mic spectra -> Xs_, last frame's weights applied -> Ys_
  void shadow_analyze(int idx, const AudioView& in) {
    const int M = cfg_.num_mics, K = cfg_.hop + 1;
    const float* src[BF_MAX_MICS];
    if (delay_) {
      delay_block(1 + idx, in, dly_out_.data());
      for (int m = 0; m < M; ++m) src[m] = dly_out_.data() + size_t(m) * cfg_.hop;
    } else {
      for (int m = 0; m < M; ++m) src[m] = in.ch(m);
    }
    for (int m = 0; m < M; ++m) kstft_analyze(sh_[size_t(idx) * (M + 1) + m], src[m], Xs_.data() + size_t(m) * K);
    bf_apply_weights(st_, Xs_.data(), Ys_.data());
  }
  void reset_delays() {
    for (auto& set : dl_)
      for (auto& d : set) d.init(delay_);
    ns_in_.clear();
    ns_out_.assign(size_t(ns_pad_), 0.f);
    ns_in_.reserve(size_t(ns_block_ + cfg_.hop));   // no allocation in process()
    ns_out_.reserve(size_t(ns_pad_ + ns_block_ + cfg_.hop));
  }
  // push hop samples of every channel of `in` into delay set `set`, write the hop samples delayed by delay_ to dst
  void delay_block(int set, const AudioView& in, float* dst) {
    const int hop = cfg_.hop;
    for (int m = 0; m < in.channels; ++m) {
      dl_[size_t(set)][size_t(m)].process(in.ch(m), dst + size_t(m) * hop, hop);
    }
  }
  int method_;
  bf_cfg cfg_{};
  // mask-MVDR
  std::unique_ptr<NoiseSuppressor> mask_ns_;
  std::string mask_type_;
  int delay_ = 0, ns_block_ = 0, ns_pad_ = 0;
  std::vector<float> ns_in_, ns_out_, ns_buf_, dly_out_, pm_;
  std::vector<std::vector<std::byte>> mstft_mem_;
  kstft* mstft_[2] = {nullptr, nullptr};
  std::vector<kcpx> Sm_, Xm_;
  std::vector<std::vector<DelayLine>> dl_;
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
  if (type == "gev") return std::make_unique<MvdrBf>(BF_GEV);   // GEV + BAN (pb_bss), steering-free
  return nullptr;
}

}  // namespace mapoc
