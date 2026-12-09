// mapoc_run: single executable entry (architecture §4), one task per run (single-module evaluation).
//   mapoc_run --task ns|doa|bf|aec --type <algo> --filelist run/filelist.tsv --hop-ms 10 --params k=v,..
// filelist.tsv columns: item  mic_wav  ref_wav|-  out_dir  aux|-
// aux (plain text, written by python/mapoc/run.py), one fact per line:
//   ref_mic <k>                     reference mic index within the item's channels
//   mic <x> <y> <z>                 geometry, one line per channel in channel order (metres, project frame)
//   channels <c0> <c1> ...          ns: channels to process (default: ref_mic)
//   steer <sample> <az> <el>        bf oracle steering track (ascending samples; held until the next line)
//   shadow <name> <wav>             bf: apply the same weights to this M-channel truth component
//   oracle_noise <wav>              bf: true M-channel noise component (mvdr / mvdr_souden with noise_cov=oracle)
//   ref_delay <samples>             aec: delay the render stream (front-end bulk alignment, >= 0)
// Writes per item: out.wav (ns/bf/aec), doa.jsonl (doa), shadow_<name>.wav (bf), perf.csv, run_item.json.
#include <algorithm>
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

struct Aux {
  int ref_mic = 0;
  ArrayGeometry geom;
  std::vector<int> channels;
  std::vector<std::array<double, 3>> steer;  // sample, az, el
  std::vector<std::pair<std::string, std::string>> shadows;
  int64_t ref_delay = 0;
  std::string oracle_noise;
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
    throw std::invalid_argument("usage: mapoc_run --task ns|doa|bf|aec --type <algo> --filelist f.tsv [--hop-ms 10] [--params k=v,..]");
  return a;
}

Aux read_aux(const std::string& path) {
  Aux x;
  if (path.empty() || path == "-") return x;
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open aux " + path);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream ss(line);
    std::string k;
    ss >> k;
    if (k == "ref_mic") ss >> x.ref_mic;
    else if (k == "mic") { std::array<float, 3> p{}; ss >> p[0] >> p[1] >> p[2]; x.geom.mic_xyz_m.push_back(p); }
    else if (k == "channels") { int c; while (ss >> c) x.channels.push_back(c); }
    else if (k == "steer") { std::array<double, 3> s{}; ss >> s[0] >> s[1] >> s[2]; x.steer.push_back(s); }
    else if (k == "shadow") { std::string n, p; ss >> n >> p; x.shadows.emplace_back(n, p); }
    else if (k == "ref_delay") ss >> x.ref_delay;
    else if (k == "oracle_noise") ss >> x.oracle_noise;
  }
  return x;
}

void write_item_json(const fs::path& dir, const RunStats& st, int block, int fs_hz, int hop, const Module& mod,
                     const std::string& extra = "") {
  std::ofstream f(dir / "perf.csv");
  f << "block,us\n";
  for (size_t i = 0; i < st.block_us.size(); ++i) f << i << "," << st.block_us[i] << "\n";
  std::vector<float> v = st.block_us;
  std::sort(v.begin(), v.end());
  auto pct = [&](double p) { return v.empty() ? 0.f : v[size_t(std::min<double>(double(v.size() - 1), p * v.size()))]; };
  double sum = 0;
  for (float x : v) sum += x;
  const double audio_s = double(st.in_frames) / fs_hz;
  const double budget_us = 1e6 * block / fs_hz;  // compute-only deadline: one native block of audio
  long miss = 0;
  for (float x : v) miss += x > budget_us;
  std::ofstream j(dir / "run_item.json");
  j << "{\"module\":\"" << mod.name() << "\",\"blocks\":" << st.blocks << ",\"block_samples\":" << block
    << ",\"hop_samples\":" << hop << ",\"latency_samples\":" << mod.latency_samples() << ",\"in_frames\":" << st.in_frames
    << ",\"ref_underrun_blocks\":" << st.ref_underrun_blocks << ",\"ref_short_eof\":" << st.ref_short_eof
    << ",\"us_mean\":" << (v.empty() ? 0 : sum / v.size()) << ",\"us_p50\":" << pct(0.5) << ",\"us_p95\":" << pct(0.95)
    << ",\"us_p99\":" << pct(0.99) << ",\"us_max\":" << (v.empty() ? 0 : v.back())
    << ",\"rtf\":" << (sum * 1e-6 / std::max(audio_s, 1e-9)) << ",\"budget_us\":" << budget_us
    << ",\"deadline_miss_blocks\":" << miss;
  const std::string ms = mod.stats_json();
  if (!ms.empty()) j << "," << ms;
  if (!extra.empty()) j << "," << extra;
  j << "}\n";
}

int hop_of(int fs, double hop_ms) { return int(std::lround(fs * hop_ms / 1000.0)); }

void run_aec(const Args& a, const std::string& mic_path, const std::string& ref_path, const Aux& aux,
             const fs::path& out_dir) {
  WavSource mic(mic_path), ref(ref_path);
  if (aux.ref_delay < 0) throw std::invalid_argument("ref_delay must be >= 0 (a causal AEC cannot use a late reference)");
  ref.delay_by(aux.ref_delay);
  if (ref.fs() != mic.fs()) throw std::invalid_argument("render fs != capture fs");
  const int hop = hop_of(mic.fs(), a.hop_ms);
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
  write_item_json(out_dir, st, aec->block_samples(), mic.fs(), hop, *aec,
                  std::string("\"linear_subtractive\":") + (aec->linear_subtractive() ? "true" : "false") +
                      ",\"ref_delay_samples\":" + std::to_string(aux.ref_delay));
}

void run_ns(const Args& a, const std::string& mic_path, const Aux& aux, const fs::path& out_dir) {
  WavSource mic(mic_path);
  std::vector<int> chans = aux.channels.empty() ? std::vector<int>{aux.ref_mic} : aux.channels;
  for (int c : chans)
    if (c < 0 || c >= mic.channels()) throw std::invalid_argument("ns channel out of range");
  const int hop = hop_of(mic.fs(), a.hop_ms);
  const int C = int(chans.size());
  auto ns = make_ns(a.type);
  StreamInfo si{mic.fs(), hop, C, 0, nullptr};
  ns->prepare(si, Params::parse(a.params));
  Runner runner(mic, nullptr, hop);
  std::vector<float> out;
  auto st = runner.run(ns->block_samples(), ns->latency_samples(), C,
                       [&](AudioView in, AudioView, AudioView o, FrameCtx& ctx) {
                         for (int i = 0; i < C; ++i) std::copy(in.ch(chans[size_t(i)]), in.ch(chans[size_t(i)]) + in.frames, o.ch(i));
                         ns->process(o, ctx);
                       },
                       out, mic.length());
  fs::create_directories(out_dir);
  write_wav((out_dir / "out.wav").string(), out.data(), C, st.out_frames, mic.fs());
  write_item_json(out_dir, st, ns->block_samples(), mic.fs(), hop, *ns);
}

void run_doa(const Args& a, const std::string& mic_path, const Aux& aux, const fs::path& out_dir) {
  WavSource mic(mic_path);
  const int hop = hop_of(mic.fs(), a.hop_ms);
  auto doa = make_doa(a.type);
  StreamInfo si{mic.fs(), hop, mic.channels(), 0, &aux.geom};
  doa->prepare(si, Params::parse(a.params));
  Runner runner(mic, nullptr, hop);
  std::vector<float> out;
  std::vector<std::string> rows;
  rows.reserve(size_t(mic.length() / std::max(1, hop)) + 4);
  const int64_t N = mic.length();
  auto st = runner.run(doa->block_samples(), 0, 1,
                       [&](AudioView in, AudioView, AudioView, FrameCtx& ctx) {
                         ctx.doa.clear();
                         doa->process(in, ctx);
                         const int64_t smp = ctx.first_sample + in.frames - 1;
                         if (!ctx.doa.empty() && smp < N) {
                           char buf[256];
                           const Doa& d = ctx.doa[0];
                           std::snprintf(buf, sizeof buf, "{\"sample\":%lld,\"t_s\":%.5f,\"sources\":[{\"az_deg\":%.3f,\"el_deg\":%.3f,\"conf\":%.5f}]}",
                                         (long long)smp, double(smp) / mic.fs(), d.az_deg, d.el_deg, d.conf);
                           rows.emplace_back(buf);
                         }
                       },
                       out, mic.length());
  fs::create_directories(out_dir);
  std::ofstream f(out_dir / "doa.jsonl");
  for (auto& r : rows) f << r << "\n";
  write_item_json(out_dir, st, doa->block_samples(), mic.fs(), hop, *doa, "\"n_estimates\":" + std::to_string(rows.size()));
}

void run_bf(const Args& a, const std::string& mic_path, const Aux& aux, const fs::path& out_dir) {
  WavSource mic(mic_path);
  if (aux.steer.empty()) throw std::invalid_argument("bf: no steering in aux (oracle track or estimated direction)");
  const int hop = hop_of(mic.fs(), a.hop_ms);
  auto bf = make_bf(a.type);
  Params p = Params::parse(a.params);
  p.kv["ref_mic"] = std::to_string(aux.ref_mic);
  p.kv["shadows"] = std::to_string(aux.shadows.size());
  StreamInfo si{mic.fs(), hop, mic.channels(), 0, &aux.geom};
  bf->prepare(si, p);
  std::vector<WavData> sh;
  for (auto& s : aux.shadows) {
    sh.push_back(read_wav(s.second));
    if (sh.back().channels != mic.channels() || sh.back().fs != mic.fs())
      throw std::invalid_argument("shadow " + s.first + ": channel count / fs differ from mic");
  }
  const int B = bf->block_samples(), M = mic.channels(), L = bf->latency_samples();
  AudioBuf shin(M, B), shout(1, B), nin(M, B);
  WavData onoise;
  if (bf->wants_oracle_noise()) {
    if (aux.oracle_noise.empty()) throw std::invalid_argument("bf: noise_cov=oracle needs 'oracle_noise <wav>' in aux");
    onoise = read_wav(aux.oracle_noise);
    if (onoise.channels != M || onoise.fs != mic.fs()) throw std::invalid_argument("oracle_noise: channels / fs differ from mic");
  }
  std::vector<std::vector<float>> shacc(sh.size());
  for (auto& v : shacc) v.reserve(size_t(mic.length() + L + 2 * B));
  size_t si_idx = 0;
  Runner runner(mic, nullptr, hop);
  std::vector<float> out;
  auto st = runner.run(B, L, 1,
                       [&](AudioView in, AudioView, AudioView o, FrameCtx& ctx) {
                         const double last = double(ctx.first_sample + in.frames - 1);
                         while (si_idx + 1 < aux.steer.size() && aux.steer[si_idx + 1][0] <= last) ++si_idx;
                         ctx.oracle_doa = Doa{float(aux.steer[si_idx][1]), float(aux.steer[si_idx][2]), 1.f};
                         if (onoise.channels) {
                           for (int m = 0; m < M; ++m)
                             for (int n = 0; n < B; ++n) {
                               const int64_t t = ctx.first_sample + n;
                               nin.ch(m)[n] = t < onoise.frames ? onoise.ch(m)[t] : 0.f;
                             }
                           bf->push_noise(nin.view());
                         }
                         bf->process(in, o, ctx);
                         for (size_t k = 0; k < sh.size(); ++k) {
                           for (int m = 0; m < M; ++m)
                             for (int n = 0; n < B; ++n) {
                               const int64_t t = ctx.first_sample + n;
                               shin.ch(m)[n] = t < sh[k].frames ? sh[k].ch(m)[t] : 0.f;
                             }
                           bf->process_shadow(int(k), shin.view(), shout.view());
                           shacc[k].insert(shacc[k].end(), shout.ch(0), shout.ch(0) + B);
                         }
                       },
                       out, mic.length());
  fs::create_directories(out_dir);
  write_wav((out_dir / "out.wav").string(), out.data(), 1, st.out_frames, mic.fs());
  for (size_t k = 0; k < sh.size(); ++k) {
    std::vector<float> y(size_t(st.out_frames), 0.f);
    for (int64_t n = 0; n < st.out_frames && n + L < int64_t(shacc[k].size()); ++n) y[size_t(n)] = shacc[k][size_t(n + L)];
    write_wav((out_dir / ("shadow_" + aux.shadows[k].first + ".wav")).string(), y.data(), 1, st.out_frames, mic.fs());
  }
  write_item_json(out_dir, st, B, mic.fs(), hop, *bf);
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
      std::string item, mic, ref, out, aux;
      std::getline(ss, item, '\t'); std::getline(ss, mic, '\t'); std::getline(ss, ref, '\t');
      std::getline(ss, out, '\t'); std::getline(ss, aux, '\t');
      try {
        const Aux x = read_aux(aux);
        if (a.task == "aec") {
          if (ref == "-" || ref.empty()) throw std::invalid_argument("aec item without render reference");
          run_aec(a, mic, ref, x, out);
        } else if (a.task == "ns") {
          run_ns(a, mic, x, out);
        } else if (a.task == "doa") {
          run_doa(a, mic, x, out);
        } else if (a.task == "bf") {
          run_bf(a, mic, x, out);
        } else {
          throw std::invalid_argument("unknown task: " + a.task);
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
