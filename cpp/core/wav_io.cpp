#include "core/wav_io.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace mapoc {
namespace {

uint32_t u32(const unsigned char* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (uint32_t(p[3]) << 24); }
uint16_t u16(const unsigned char* p) { return uint16_t(p[0] | (p[1] << 8)); }

}  // namespace

WavData read_wav(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<unsigned char> b((std::istreambuf_iterator<char>(f)), {});
  if (b.size() < 12 || std::memcmp(b.data(), "RIFF", 4) || std::memcmp(b.data() + 8, "WAVE", 4))
    throw std::runtime_error("not a RIFF/WAVE file: " + path);
  int fmt = 0, ch = 0, fs = 0, bits = 0;
  const unsigned char* data = nullptr;
  size_t data_len = 0;
  for (size_t pos = 12; pos + 8 <= b.size();) {
    const unsigned char* c = b.data() + pos;
    size_t len = u32(c + 4);
    if (!std::memcmp(c, "fmt ", 4)) {
      fmt = u16(c + 8); ch = u16(c + 10); fs = int(u32(c + 12)); bits = u16(c + 22);
      if (fmt == 0xFFFE && len >= 40) fmt = u16(c + 8 + 24);  // WAVE_FORMAT_EXTENSIBLE subformat
    } else if (!std::memcmp(c, "data", 4)) {
      data = c + 8;
      data_len = std::min(len, b.size() - pos - 8);
    }
    pos += 8 + len + (len & 1);
  }
  if (!data || !ch) throw std::runtime_error("missing fmt/data chunk: " + path);
  const int bps = bits / 8;
  WavData w;
  w.fs = fs; w.channels = ch; w.frames = int64_t(data_len / (size_t(bps) * ch));
  w.planar.resize(size_t(w.frames) * ch);
  for (int64_t n = 0; n < w.frames; ++n)
    for (int c = 0; c < ch; ++c) {
      const unsigned char* s = data + (size_t(n) * ch + c) * bps;
      float v;
      if (fmt == 3 && bits == 32) std::memcpy(&v, s, 4);
      else if (fmt == 3 && bits == 64) { double d; std::memcpy(&d, s, 8); v = float(d); }   // e.g. LOCATA raw
      else if (fmt == 1 && bits == 16) v = int16_t(u16(s)) / 32768.f;
      else if (fmt == 1 && bits == 24) v = float(int32_t((s[0] << 8) | (s[1] << 16) | (uint32_t(s[2]) << 24)) >> 8) / 8388608.f;
      else if (fmt == 1 && bits == 32) v = float(int32_t(u32(s))) / 2147483648.f;
      else throw std::runtime_error("unsupported WAV format " + std::to_string(fmt) + "/" + std::to_string(bits) + ": " + path);
      w.planar[size_t(c) * w.frames + n] = v;
    }
  return w;
}

void write_wav(const std::string& path, const float* planar, int ch, int64_t frames, int fs) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  auto w32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
  auto w16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
  const uint32_t data_len = uint32_t(frames * ch * 4);
  f.write("RIFF", 4); w32(36 + data_len); f.write("WAVE", 4);
  f.write("fmt ", 4); w32(16); w16(3); w16(uint16_t(ch)); w32(uint32_t(fs)); w32(uint32_t(fs * ch * 4));
  w16(uint16_t(ch * 4)); w16(32);
  f.write("data", 4); w32(data_len);
  std::vector<float> inter(size_t(frames) * ch);
  for (int64_t n = 0; n < frames; ++n)
    for (int c = 0; c < ch; ++c) inter[size_t(n) * ch + c] = planar[size_t(c) * frames + n];
  f.write(reinterpret_cast<const char*>(inter.data()), std::streamsize(inter.size() * 4));
}

}  // namespace mapoc
