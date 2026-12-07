// mapoc_run: single executable entry (architecture v2 §4).
//   mapoc_run --task aec --type pbfdaf --filelist run/filelist.tsv --hop-ms 10 --params mu=0.5,filter_ms=200
// filelist.tsv columns: item  mic_wav  ref_wav|-  out_dir
// Writes per item: out_dir/out.wav, out_dir/perf.csv (block, us), out_dir/run_item.json
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "core/module.h"
#include "core/wav_io.h"
#include "io/sources.h"
#include "pipeline/runner.h"

using namespace mapoc;
namespace fs = std::filesystem;

namespace {

struct Args {
  std::string task, type, filelist, params;
  double hop_ms = 10;
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string k = argv[i], v = argv[i + 1];
    if (k == "--task") a.task = v;
    else if (k == "--type") a.type = v;
    else if (k == "--filelist") a.filelist = v;
    else if (k == "--params") a.params = v;
    else if (k == "--hop-ms") a.hop_ms = std::stod(v);
    else throw std::invalid_argument("unknown arg " + k);
  }
  if (a.task.empty() || a.type.empty() || a.filelist.empty())
    throw std::invalid_argument("usage: mapoc_run --task aec --type pbfdaf --filelist f.tsv [--hop-ms 10] [--params k=v,..]");
  return a;
}

void write_perf(const fs::path& dir, const RunStats& st, int block, int fs_hz) {
  std::ofstream f(dir / "perf.csv");
  f << "block,us\n";
  for (size_t i = 0; i < st.block_us.size(); ++i) f << i << "," << st.block_us[i] << "\n";
  std::vector<float> v = st.block_us;
  std::sort(v.begin(), v.end());
  auto pct = [&](double p) { return v.empty() ? 0.f : v[size_t(std::min<double>(v.size() - 1, p * v.size()))]; };
  double sum = 0;
  for (float x : v) sum += x;
  const double audio_s = double(st.in_frames) / fs_hz;
  std::ofstream j(dir / "run_item.json");
  j << "{\"blocks\":" << st.blocks << ",\"block_samples\":" << block << ",\"in_frames\":" << st.in_frames
    << ",\"ref_underrun_blocks\":" << st.ref_underrun_blocks << ",\"ref_short_eof\":" << st.ref_short_eof
    << ",\"us_mean\":" << (v.empty() ? 0 : sum / v.size()) << ",\"us_p95\":" << pct(0.95) << ",\"us_p99\":" << pct(0.99)
    << ",\"us_max\":" << (v.empty() ? 0 : v.back()) << ",\"rtf\":" << (sum * 1e-6 / std::max(audio_s, 1e-9)) << "}\n";
}

int run_aec(const Args& a, const std::string& mic_path, const std::string& ref_path, const fs::path& out_dir) {
  WavSource mic(mic_path), ref(ref_path);
  const int hop = int(std::lround(mic.fs() * a.hop_ms / 1000.0));
  auto aec = make_aec(a.type);
  StreamInfo si{mic.fs(), hop, mic.channels(), ref.channels(), nullptr};
  aec->prepare(si, Params::parse(a.params));
  Runner runner(mic, &ref, hop);
  std::vector<float> out;
  auto st = runner.run(aec->block_samples(), aec->latency_samples(), mic.channels(),
                       [&](AudioView in, AudioView r, AudioView o, FrameCtx& ctx) {
                         aec->push_render(r);
                         for (int c = 0; c < in.channels; ++c) std::copy(in.ch(c), in.ch(c) + in.frames, o.ch(c));
                         aec->process_capture(o, ctx);
                       },
                       out, mic.length());
  fs::create_directories(out_dir);
  write_wav((out_dir / "out.wav").string(), out.data(), mic.channels(), st.out_frames, mic.fs());
  write_perf(out_dir, st, aec->block_samples(), mic.fs());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Args a = parse(argc, argv);
    std::ifstream fl(a.filelist);
    if (!fl) throw std::runtime_error("cannot open filelist " + a.filelist);
    std::string line;
    int n = 0, failed = 0;
    while (std::getline(fl, line)) {
      if (line.empty()) continue;
      std::istringstream ss(line);
      std::string item, mic, ref, out;
      std::getline(ss, item, '\t'); std::getline(ss, mic, '\t'); std::getline(ss, ref, '\t'); std::getline(ss, out, '\t');
      try {
        if (a.task == "aec") {
          if (ref == "-" || ref.empty()) throw std::invalid_argument("aec item without render reference");
          run_aec(a, mic, ref, out);
        } else {
          throw std::invalid_argument("task not implemented in C++ yet: " + a.task);
        }
        ++n;
      } catch (const std::exception& e) {
        std::cerr << "[mapoc_run] " << item << ": " << e.what() << "\n";
        ++failed;
      }
    }
    std::cerr << "[mapoc_run] processed " << n << " item(s), failed " << failed << "\n";
    return failed ? 1 : 0;
  } catch (const std::exception& e) {
    std::cerr << "[mapoc_run] " << e.what() << "\n";
    return 2;
  }
}
