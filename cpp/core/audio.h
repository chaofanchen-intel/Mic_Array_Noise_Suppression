// Core host-side types (architecture v2 §5). Planar float32 everywhere.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace mapoc {

struct AudioView {  // non-owning, planar: [channels][frames]
  float* data = nullptr;
  int channels = 0;
  int frames = 0;
  int stride = 0;  // distance between channel starts (>= frames); 0 means == frames
  float* ch(int c) const { return data + static_cast<size_t>(c) * (stride ? stride : frames); }
};

// Owning planar buffer, allocated once (prepare), never resized in process().
class AudioBuf {
 public:
  AudioBuf() = default;
  AudioBuf(int channels, int frames) { resize(channels, frames); }
  void resize(int channels, int frames) {
    ch_ = channels; fr_ = frames;
    buf_.assign(static_cast<size_t>(channels) * frames, 0.f);
  }
  AudioView view() { return {buf_.data(), ch_, fr_, fr_}; }
  AudioView view(int first_frame, int frames) { return {buf_.data() + first_frame, ch_, frames, fr_}; }
  float* ch(int c) { return buf_.data() + static_cast<size_t>(c) * fr_; }
  int channels() const { return ch_; }
  int frames() const { return fr_; }
  void zero() { std::fill(buf_.begin(), buf_.end(), 0.f); }

 private:
  std::vector<float> buf_;
  int ch_ = 0, fr_ = 0;
};

struct ArrayGeometry {
  std::vector<std::array<float, 3>> mic_xyz_m;
};

struct StreamInfo {
  int fs = 0;        // 16000 | 48000 (any)
  int hop = 0;       // runner hop in samples = fs * hop_ms / 1000
  int num_mics = 0;  // M
  int num_refs = 0;  // R (0 = no reference)
  const ArrayGeometry* geometry = nullptr;
};

struct Doa {
  float az_deg = 0, el_deg = 0, conf = 0;
};

struct FrameCtx {
  int64_t index = 0;          // block index
  int64_t first_sample = 0;   // first input sample of this block
  int64_t timestamp_ns = 0;
  std::optional<Doa> oracle_doa;
  std::vector<Doa> doa;       // reserved capacity; not grown in process()
  float vad = -1.f;           // -1 unknown
  int double_talk = -1;       // -1 unknown, 0/1
  bool ref_valid = true;      // false on render underrun (zeros were substituted)
};

// Parameters from the config layer (modules never parse YAML/JSON).
struct Params {
  std::map<std::string, std::string> kv;
  double num(const std::string& k, double def) const {
    auto it = kv.find(k);
    return it == kv.end() ? def : std::stod(it->second);
  }
  std::string str(const std::string& k, const std::string& def) const {
    auto it = kv.find(k);
    return it == kv.end() ? def : it->second;
  }
  static Params parse(const std::string& csv);  // "a=1,b=x"
};

inline Params Params::parse(const std::string& csv) {
  Params p;
  size_t i = 0;
  while (i < csv.size()) {
    size_t j = csv.find(',', i);
    if (j == std::string::npos) j = csv.size();
    auto tok = csv.substr(i, j - i);
    auto eq = tok.find('=');
    if (eq != std::string::npos) p.kv[tok.substr(0, eq)] = tok.substr(eq + 1);
    i = j + 1;
  }
  return p;
}

}  // namespace mapoc
