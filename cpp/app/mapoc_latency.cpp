// mapoc_latency: measure the input->output delay of every NS / BF / AEC module through its host wrapper and
// compare it with the declared latency_samples() (which the runner uses to align outputs with truth).
//
// Probe: high-SNR noise bursts (200 ms on / 100 ms off, +40 dB over a white floor), so that every enhancement
// module passes them with near-unit gain; the delay is the integer cross-correlation peak between the
// reference-mic input and the output, searched in [0, 4096) samples.
//   NS : 1 channel.   BF : broadside plane wave (az 0, el 90 => identical at all mics) on UCA6, steered at it.
//   AEC: the probe is the near-end (M=6 copies); the render is independent white noise -> nothing to cancel.
// Output: one JSON line per (module, fs); exit code 1 if |measured - declared| > tolerance (2 samples).
// Usage: mapoc_latency [--json out.jsonl]
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "core/module.h"

using namespace mapoc;

namespace {

std::vector<float> probe(int n, int fs, unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<float> d(0.f, 1.f);
  std::vector<float> x(static_cast<size_t>(n), 0.f);
  const int on = fs / 5, period = 3 * fs / 10;
  for (int i = 0; i < n; ++i) x[size_t(i)] = d(g) * ((i % period) < on ? 0.1f : 0.001f);
  return x;
}

int xcorr_lag(const std::vector<float>& a, const std::vector<float>& b, int max_lag, int skip) {
  int best = 0;
  double bv = -1e300;
  const int n = int(std::min(a.size(), b.size()));
  for (int L = 0; L < max_lag; ++L) {
    double s = 0.0;
    for (int i = skip; i + L < n; ++i) s += double(a[size_t(i)]) * b[size_t(i + L)];
    if (s > bv) { bv = s; best = L; }
  }
  return best;
}

struct Row { std::string task, type; int fs, block, declared, measured; };

Row run_one(const std::string& task, const std::string& type, int fs) {
  const int hop = fs / 100, M = task == "ns" ? 1 : 6, n = fs * 3;
  ArrayGeometry geom;
  for (int m = 0; m < M; ++m)
    geom.mic_xyz_m.push_back({0.0463f * std::cos(2.f * 3.14159265f * m / M), 0.0463f * std::sin(2.f * 3.14159265f * m / M), 0.f});
  const std::vector<float> x = probe(n, fs, 7);
  std::vector<float> mic(static_cast<size_t>(M * hop), 0.f), out(static_cast<size_t>(n), 0.f), y(static_cast<size_t>(hop), 0.f);
  int block = 0, declared = 0;
  auto feed = [&](int st) {
    for (int m = 0; m < M; ++m)
      for (int i = 0; i < hop; ++i) mic[size_t(m) * hop + i] = x[size_t(st + i)];
  };
  FrameCtx ctx;
  if (task == "ns") {
    auto ns = make_ns(type);
    StreamInfo si{fs, hop, 1, 0, nullptr};
    ns->prepare(si, Params{});
    block = ns->block_samples(); declared = ns->latency_samples();
    const int step = block > 0 ? block : hop;  // native block (e.g. 128 for denseunet_ll), else the hop
    std::vector<float> b(static_cast<size_t>(step));
    for (int st = 0; st + step <= n; st += step) {
      std::copy(x.begin() + st, x.begin() + st + step, b.begin());
      AudioView io{b.data(), 1, step, step};
      ns->process(io, ctx);
      std::copy(b.begin(), b.end(), out.begin() + st);
    }
  } else if (task == "bf") {
    auto bf = make_bf(type);
    StreamInfo si{fs, hop, M, 0, &geom};
    bf->prepare(si, Params::parse("ref_mic=0,shadows=0"));
    block = bf->block_samples(); declared = bf->latency_samples();
    ctx.oracle_doa = Doa{0.f, 90.f, 1.f};
    for (int st = 0; st + hop <= n; st += hop) {
      feed(st);
      AudioView in{mic.data(), M, hop, hop}, o{y.data(), 1, hop, hop};
      bf->process(in, o, ctx);
      std::copy(y.begin(), y.end(), out.begin() + st);
    }
  } else {
    auto aec = make_aec(type);
    StreamInfo si{fs, hop, M, 1, &geom};
    aec->prepare(si, Params{});
    block = aec->block_samples(); declared = aec->latency_samples();
    const int step = block > 0 ? block : hop;  // native block (e.g. 128 for dtln_aec), else the hop
    std::mt19937 g(9);
    std::normal_distribution<float> d(0.f, 0.05f);
    std::vector<float> ref(static_cast<size_t>(step), 0.f), cap(static_cast<size_t>(M * step), 0.f);
    for (int st = 0; st + step <= n; st += step) {
      for (auto& v : ref) v = d(g);
      aec->push_render(AudioView{ref.data(), 1, step, step});
      for (int m = 0; m < M; ++m)
        for (int i = 0; i < step; ++i) cap[size_t(m) * step + i] = x[size_t(st + i)];
      AudioView io{cap.data(), M, step, step};
      aec->process_capture(io, ctx);
      std::copy(cap.begin(), cap.begin() + step, out.begin() + st);
    }
  }
  return {task, type, fs, block, declared, xcorr_lag(x, out, 4096, fs / 2)};
}

}  // namespace

int main(int argc, char** argv) {
  std::string json;
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--json") json = argv[i + 1];
  std::vector<std::pair<std::string, std::string>> mods = {
      {"ns", "omlsa"}, {"ns", "lsa"}, {"ns", "wiener"},
      {"bf", "das"}, {"bf", "sd"}, {"bf", "mpdr"}, {"bf", "mvdr"}, {"bf", "mvdr_rtf"}, {"bf", "mvdr_souden"},
      {"aec", "pbfdaf_vss"}};
#ifdef MAPOC_WITH_SPEEX
  mods.insert(mods.end(), {{"ns", "speex_ns"}, {"aec", "speex_mdf"}});
#endif
#ifdef MAPOC_WITH_WEBRTC
  mods.insert(mods.end(), {{"ns", "webrtc_ns"}, {"aec", "webrtc_aec3"}});
#endif
#ifdef MAPOC_WITH_OPENVINO
  mods.insert(mods.end(), {{"ns", "denseunet_ll"}, {"ns", "gtcrn"}, {"aec", "ms_aec_icassp2022"}});
  if (std::ifstream(std::string(MAPOC_MODELS_DIR) + "/dtln_aec/dtln_aec_512_1.tflite").good()) { mods.push_back({"aec", "dtln_aec"}); mods.push_back({"aec", "cascade"}); }   // cascade default: pbfdaf_vss -> dtln_aec
  // DeepFilterNet3 is exported locally (scripts/export_dfn3.py); checked once the model exists
  if (std::ifstream(std::string(MAPOC_MODELS_DIR) + "/dfn3/dfn3_stream.onnx").good()) mods.push_back({"ns", "dfn3"});
#endif
  auto fs_ok = [](const std::string& type, int fs) {   // 16 kHz-only / 48 kHz-only models
    if (type == "dfn3") return fs == 48000;
    return fs == 16000 || (type != "denseunet_ll" && type != "gtcrn" && type != "ms_aec_icassp2022" && type != "dtln_aec" && type != "cascade");
  };
  std::ofstream jf;
  if (!json.empty()) jf.open(json);
  int bad = 0;
  std::printf("%-4s %-12s %6s %6s %9s %9s %8s  %s\n", "task", "type", "fs", "block", "declared", "measured", "alg_ms", "");
  for (int fs : {16000, 48000})
    for (auto& [task, type] : mods) {
      if (!fs_ok(type, fs)) continue;
      const Row r = run_one(task, type, fs);
      const bool ok = std::abs(r.measured - r.declared) <= 2;
      bad += !ok;
      std::printf("%-4s %-12s %6d %6d %9d %9d %8.2f  %s\n", r.task.c_str(), r.type.c_str(), r.fs, r.block, r.declared,
                  r.measured, 1000.0 * r.declared / r.fs, ok ? "ok" : "MISMATCH");
      if (jf)
        jf << "{\"task\":\"" << r.task << "\",\"type\":\"" << r.type << "\",\"fs\":" << r.fs << ",\"block_samples\":" << r.block
           << ",\"declared_latency_samples\":" << r.declared << ",\"measured_latency_samples\":" << r.measured
           << ",\"algorithmic_latency_ms\":" << 1000.0 * r.declared / r.fs
           << ",\"buffering_ms\":" << 1000.0 * (r.block ? r.block : r.fs / 100) / r.fs << ",\"ok\":" << (ok ? "true" : "false")
           << "}\n";
    }
  return bad ? 1 : 0;
}
