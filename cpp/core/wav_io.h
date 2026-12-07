// Minimal RIFF/WAVE reader/writer: PCM16/24/32 and IEEE float32 in, float32 out. Planar in memory.
#pragma once
#include <string>
#include <vector>

namespace mapoc {

struct WavData {
  int fs = 0;
  int channels = 0;
  int64_t frames = 0;
  std::vector<float> planar;  // [channels][frames]
  float* ch(int c) { return planar.data() + static_cast<size_t>(c) * frames; }
};

WavData read_wav(const std::string& path);                       // throws std::runtime_error
void write_wav(const std::string& path, const float* planar, int channels, int64_t frames, int fs);

}  // namespace mapoc
