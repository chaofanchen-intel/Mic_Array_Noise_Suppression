// Host wrapper: NoiseSuppressor -> kernels/ns_imcra.h. Types: omlsa | lsa | wiener (all IMCRA noise PSD).
// One kernel instance per processed channel (C channels in, C out, in place).
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/module.h"
#include "kernels/ns_imcra.h"

namespace mapoc {

class ImcraNs : public NoiseSuppressor {
 public:
  explicit ImcraNs(int gain, std::string nm) : gain_(gain), name_(std::move(nm)) {}
  std::string name() const override { return name_; }
  void prepare(const StreamInfo& s, const Params& p) override {
    ns_imcra_cfg c;
    ns_imcra_default_cfg(&c, s.fs, s.hop, gain_);
    c.g_min_db = float(p.num("g_min_db", c.g_min_db));
    c.eta_min_db = float(p.num("eta_min_db", c.eta_min_db));
    c.alpha_eta = float(p.num("alpha_eta", c.alpha_eta));
    c.alpha_s = float(p.num("alpha_s", c.alpha_s));
    c.alpha_d = float(p.num("alpha_d", c.alpha_d));
    c.beta = float(p.num("beta", c.beta));
    c.min_win_s = float(p.num("min_win_s", c.min_win_s));
    c.q_max = float(p.num("q_max", c.q_max));
    c.f_lo_hz = float(p.num("f_lo_hz", c.f_lo_hz));
    cfg_ = c;
    const size_t sz = ns_imcra_mem_size(&c);
    if (!sz) throw std::invalid_argument(name_ + ": invalid configuration");
    const int C = std::max(1, s.num_mics);
    mem_.assign(size_t(C), std::vector<std::byte>(sz));
    st_.assign(size_t(C), nullptr);
    for (int i = 0; i < C; ++i) {
      st_[size_t(i)] = ns_imcra_init(mem_[size_t(i)].data(), sz, &c);
      if (!st_[size_t(i)]) throw std::runtime_error(name_ + ": init failed");
    }
  }
  void reset() override {
    for (auto* s : st_) ns_imcra_reset(s);
  }
  int block_samples() const override { return cfg_.hop; }
  int latency_samples() const override { return cfg_.hop; }
  void process(AudioView io, FrameCtx&) override {
    for (int c = 0; c < io.channels; ++c) ns_imcra_process(st_[size_t(c)], io.ch(c));
  }

 private:
  int gain_;
  std::string name_;
  ns_imcra_cfg cfg_{};
  std::vector<std::vector<std::byte>> mem_;
  std::vector<ns_imcra*> st_;
};

std::unique_ptr<NoiseSuppressor> make_imcra_ns(const std::string& type) {
  if (type == "omlsa") return std::make_unique<ImcraNs>(NS_GAIN_OMLSA, type);
  if (type == "lsa") return std::make_unique<ImcraNs>(NS_GAIN_LSA, type);
  if (type == "wiener") return std::make_unique<ImcraNs>(NS_GAIN_WIENER, type);
  return nullptr;
}

}  // namespace mapoc
