// mapoc_run: single executable entry (architecture §4), one task per run (single-module evaluation).
//   mapoc_run --task ns|doa|bf|aec|pipeline --type <algo> --filelist run/filelist.tsv --hop-ms 10 --params k=v,..
// filelist.tsv columns: item  mic_wav  ref_wav|-  out_dir  aux|-
// aux (plain text, written by python/mapoc/run.py), one fact per line:
//   ref_mic <k>                     reference mic index within the item's channels
//   mic <x> <y> <z>                 geometry, one line per channel in channel order (metres, project frame)
//   channels <c0> <c1> ...          ns: channels to process (default: ref_mic)
//   steer <sample> <az> <el>        bf oracle steering track (ascending samples; held until the next line)
//   steer_doa <type> [k=v,..]       bf estimated steering: run this DoA module (tracker) causally on the same
//                                   blocks, its latest output steers the beamformer (0 deg until the first track)
//   shadow <name> <wav>             bf: apply the same weights to this M-channel truth component
//   oracle_noise <wav>              bf: true M-channel noise component (mvdr / mvdr_souden with noise_cov=oracle)
//   ref_delay <samples>             aec: delay the render stream (front-end bulk alignment, >= 0)
//   ref_align <stream|fixed> [k=v,..]  aec / pipeline: causal render alignment (frontend/render_align.h): a delay
//                                   line driven by the streaming bulk-delay estimator (stream) or a calibrated delay
//                                   (fixed, fixed_ms=); the AEC / RES stages are reset whenever the delay moves.
// task pipeline (--type pipeline): AEC (M -> M, optional) -> BF (M -> 1, steered by the aux steer / steer_doa lines,
//   the DoA tracker running on the AEC output) -> NS (1 ch, optional). Stages and their parameters come from --params:
//   aec=<type>|none bf=<type> ns=<type>|none, aec_<k>=<v> / bf_<k>=<v> / ns_<k>=<v> -> stage parameter <k>.
//   The stream moves in the AEC's native block (else the hop); BF / DoA are prepared with that block, the NS runs
//   through a MonoBlockAdapter. Output 1 ch aligned with the ref mic; latency = L_aec + L_bf + D_ns + L_ns.
//   sw=none|gain|log (+ sw_lo, sw_hi dB, sw_tau s, sw_w0): BF switch for structure B. A second RES runs on the ref
//   mic; the beam and ref-mic RES outputs are cross-faded by the gain the beam adds after echo suppression
//   (log: always beam, only writes switch.jsonl). Costs one extra RES instance.
// Writes per item: out.wav (ns/bf/aec/pipeline), doa.jsonl (doa), shadow_<name>.wav (bf), perf.csv, run_item.json.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "core/delay_line.h"
#include "core/module.h"
#include "core/wav_io.h"
#include "io/sources.h"
#include "frontend/render_align.h"
#include "pipeline/block_adapter.h"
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
  std::string steer_doa, steer_doa_params;    // estimated steering: DoA type and params
  std::vector<std::pair<std::string, std::string>> shadows;
  int64_t ref_delay = 0;
  std::string ref_align, ref_align_params;   // mode, params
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
    throw std::invalid_argument("usage: mapoc_run --task ns|doa|bf|aec|pipeline --type <algo> --filelist f.tsv [--hop-ms 10] [--params k=v,..]");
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
    else if (k == "steer_doa") ss >> x.steer_doa >> x.steer_doa_params;
    else if (k == "shadow") { std::string n, p; ss >> n >> p; x.shadows.emplace_back(n, p); }
    else if (k == "ref_delay") ss >> x.ref_delay;
    else if (k == "ref_align") ss >> x.ref_align >> x.ref_align_params;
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
  if (st.paced) {   // MAPOC_PACE=realtime: response = completion - arrival; miss = not done before the next block
    std::vector<float> r = st.resp_us;
    const size_t skip = std::min(r.size(), size_t(std::lround(double(fs_hz) / block)));   // first 1 s (warm-up)
    std::vector<float> rs(r.begin() + long(skip), r.end());
    std::sort(r.begin(), r.end());
    std::sort(rs.begin(), rs.end());
    auto q = [](const std::vector<float>& x, double p) { return x.empty() ? 0.f : x[size_t(std::min<double>(double(x.size() - 1), p * x.size()))]; };
    long rmiss = 0, rmiss_ss = 0;
    for (size_t i = 0; i < st.resp_us.size(); ++i) {
      const bool m = st.resp_us[i] > budget_us;
      rmiss += m;
      rmiss_ss += m && i >= skip;
    }
    j << ",\"pace\":\"realtime\",\"resp_us_p50\":" << q(r, 0.5) << ",\"resp_us_p99\":" << q(r, 0.99)
      << ",\"resp_us_max\":" << (r.empty() ? 0.f : r.back()) << ",\"resp_miss_blocks\":" << rmiss
      << ",\"resp_us_p99_after1s\":" << q(rs, 0.99) << ",\"resp_us_max_after1s\":" << (rs.empty() ? 0.f : rs.back())
      << ",\"resp_miss_blocks_after1s\":" << rmiss_ss << ",\"rt_prio\":" << st.rt_prio;
    if (!st.rt_error.empty()) j << ",\"rt_error\":\"" << st.rt_error << "\"";
  }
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
  const int blk = aec->block_samples() > 0 ? aec->block_samples() : hop;
  RenderAligner align;
  if (!aux.ref_align.empty()) {
    if (aux.ref_delay != 0) throw std::invalid_argument("ref_align and ref_delay are exclusive");
    align.init(aux.ref_align, Params::parse(aux.ref_align_params), mic.fs(), blk, ref.channels());
  }
  long align_resets = 0;
  Runner runner(mic, &ref, hop);
  std::vector<float> out;
  auto st = runner.run(aec->block_samples(), aec->latency_samples(), mic.channels(),
                       [&](AudioView in, AudioView r, AudioView o, FrameCtx& ctx) {
                         if (align.enabled()) {
                           r = align.process(in.ch(aux.ref_mic), r);
                           if (align.changed()) { aec->reset(); ++align_resets; }
                         }
                         aec->push_render(r);
                         for (int c = 0; c < in.channels; ++c) std::copy(in.ch(c), in.ch(c) + in.frames, o.ch(c));
                         aec->process_capture(o, ctx);
                       },
                       out, mic.length());
  fs::create_directories(out_dir);
  write_wav((out_dir / "out.wav").string(), out.data(), mic.channels(), st.out_frames, mic.fs());
  write_item_json(out_dir, st, aec->block_samples(), mic.fs(), hop, *aec,
                  std::string("\"linear_subtractive\":") + (aec->linear_subtractive() ? "true" : "false") +
                      ",\"ref_delay_samples\":" + std::to_string(aux.ref_delay) +
                      (align.enabled() ? "," + align.stats_json() + ",\"align_resets\":" + std::to_string(align_resets) : ""));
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
  if (aux.steer.empty() == aux.steer_doa.empty())
    throw std::invalid_argument("bf: aux needs exactly one of 'steer' (oracle track) or 'steer_doa' (estimated)");
  const int hop = hop_of(mic.fs(), a.hop_ms);
  auto bf = make_bf(a.type);
  Params p = Params::parse(a.params);
  p.kv["ref_mic"] = std::to_string(aux.ref_mic);
  p.kv["shadows"] = std::to_string(aux.shadows.size());
  StreamInfo si{mic.fs(), hop, mic.channels(), 0, &aux.geom};
  bf->prepare(si, p);
  std::unique_ptr<DoaEstimator> doa;
  if (!aux.steer_doa.empty()) {
    doa = make_doa(aux.steer_doa);
    doa->prepare(si, Params::parse(aux.steer_doa_params));
    if (doa->block_samples() != bf->block_samples()) throw std::invalid_argument("bf: steer_doa block != bf block");
  }
  long n_steer = 0;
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
                         if (doa) {                    // causal estimated steering: DoA tracker on the same block
                           ctx.doa.clear();
                           doa->process(in, ctx);
                           n_steer += !ctx.doa.empty();
                         } else {
                           const double last = double(ctx.first_sample + in.frames - 1);
                           while (si_idx + 1 < aux.steer.size() && aux.steer[si_idx + 1][0] <= last) ++si_idx;
                           ctx.oracle_doa = Doa{float(aux.steer[si_idx][1]), float(aux.steer[si_idx][2]), 1.f};
                         }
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
  write_item_json(out_dir, st, B, mic.fs(), hop, *bf,
                  doa ? "\"steer_doa\":\"" + aux.steer_doa + "\",\"steer_updates\":" + std::to_string(n_steer) : "");
}

// Pipeline summary for run_item.json: name, total latency, the stages' own stats.
struct PipelineInfo : Module {
  std::string desc, stats;
  int latency = 0;
  void prepare(const StreamInfo&, const Params&) override {}
  void reset() override {}
  int block_samples() const override { return 0; }
  int latency_samples() const override { return latency; }
  std::string name() const override { return "pipeline"; }
  std::string stats_json() const override { return stats; }
};

void run_pipeline(const Args& a, const std::string& mic_path, const std::string& ref_path, const Aux& aux,
                  const fs::path& out_dir) {
  WavSource mic(mic_path);
  const Params p = Params::parse(a.params);
  Params pa, pb, pr, pn;
  for (const auto& [k, v] : p.kv) {
    if (k.rfind("aec_", 0) == 0) pa.kv[k.substr(4)] = v;
    if (k.rfind("bf_", 0) == 0) pb.kv[k.substr(3)] = v;
    if (k.rfind("res_", 0) == 0) pr.kv[k.substr(4)] = v;
    if (k.rfind("ns_", 0) == 0) pn.kv[k.substr(3)] = v;
  }
  const std::string ta = p.str("aec", "none"), tb = p.str("bf", "mvdr"), tr = p.str("res", "none"), tn = p.str("ns", "none");
  if (tb != "none" && aux.steer.empty() == aux.steer_doa.empty())
    throw std::invalid_argument("pipeline: aux needs exactly one of 'steer' (oracle track) or 'steer_doa' (estimated)");
  const int hop = hop_of(mic.fs(), a.hop_ms), M = mic.channels();
  std::unique_ptr<WavSource> ref;
  std::unique_ptr<Aec> aec;
  int B = hop;
  if (ta != "none" || tr != "none") {
    if (ref_path == "-" || ref_path.empty()) throw std::invalid_argument("pipeline: aec / res stage without render reference");
    ref = std::make_unique<WavSource>(ref_path);
    if (aux.ref_delay < 0) throw std::invalid_argument("ref_delay must be >= 0");
    ref->delay_by(aux.ref_delay);
    if (ref->fs() != mic.fs()) throw std::invalid_argument("render fs != capture fs");
  }
  // structure B: residual-echo stage on the beam (1 channel). The chain runs at its native block (as in cascade_aec).
  std::unique_ptr<Aec> res;
  if (tr != "none") {
    if (tb == "none") throw std::invalid_argument("pipeline: res= needs a beamformer (use a cascade AEC without BF)");
    res = make_aec(tr);
    res->prepare(StreamInfo{mic.fs(), hop, 1, ref->channels(), nullptr}, pr);
    if (res->block_samples() > 0) B = res->block_samples();
  }
  if (ta != "none") {
    aec = make_aec(ta);
    aec->prepare(StreamInfo{mic.fs(), B, M, ref->channels(), &aux.geom}, pa);
    if (aec->block_samples() > 0 && aec->block_samples() != B) {
      if (res) throw std::invalid_argument("pipeline: AEC block != RES block");
      B = aec->block_samples();
    }
  }
  // res=pf (classical post-filter): its echo estimate is the per-mic linear echo estimate (mic - AEC output) passed
  // through the same beamformer weights (shadow stream 0), i.e. aligned with the beam.
  const bool pf = res && res->needs_echo_estimate();
  if (pf && (!aec || !aec->linear_subtractive()))
    throw std::invalid_argument("pipeline: res=pf needs a linear-subtractive AEC stage (aec=pbfdaf_vss)");
  std::unique_ptr<Beamformer> bf;            // bf=none: pass the ref mic through (ablation: no beamforming)
  pb.kv["ref_mic"] = std::to_string(aux.ref_mic);
  pb.kv["shadows"] = pf ? "1" : "0";
  const StreamInfo sb{mic.fs(), B, M, 0, &aux.geom};
  if (tb != "none") {
    bf = make_bf(tb);
    bf->prepare(sb, pb);
    if (bf->block_samples() > 0 && bf->block_samples() != B) throw std::invalid_argument("pipeline: BF block != stream block");
    if (pf && !bf->supports_shadow()) throw std::invalid_argument("pipeline: res=pf needs a beamformer with shadow streams");
  }
  AudioBuf din(M, B), yhat(M, B), ybeam(1, B), yref(1, B);
  AudioView ybv{ybeam.ch(0), 1, B, B}, yrv{yref.ch(0), 1, B, B};
  DelayLine dqy;
  dqy.init(pf && bf ? bf->latency_samples() : 0);
  std::unique_ptr<DoaEstimator> doa;
  if (bf && !aux.steer_doa.empty()) {
    doa = make_doa(aux.steer_doa);
    doa->prepare(sb, Params::parse(aux.steer_doa_params));
    if (doa->block_samples() > 0 && doa->block_samples() != B) throw std::invalid_argument("pipeline: DoA block != stream block");
  }
  std::unique_ptr<NoiseSuppressor> ns;
  MonoBlockAdapter nsa;
  if (tn != "none") {
    ns = make_ns(tn);
    ns->prepare(StreamInfo{mic.fs(), B, 1, 0, nullptr}, pn);
    nsa.init(B, ns->block_samples());
  }
  PipelineInfo info;
  const int La = aec ? aec->latency_samples() : 0, Lb = bf ? bf->latency_samples() : 0,
            Lr = res ? res->latency_samples() : 0, Ln = ns ? nsa.delay() + ns->latency_samples() : 0;
  info.latency = La + Lb + Lr + Ln;
  AudioBuf work(M, B);
  // the RES sees the beam La + Lb samples late, so its render reference is delayed by the same amount
  const int R = ref ? ref->channels() : 0, Dr = La + Lb;
  std::vector<DelayLine> rq(static_cast<size_t>(R));
  for (auto& q : rq) q.init(Dr);
  AudioBuf rdel(std::max(R, 1), B);
  // BF switch (sw=gain, structure B only): a second RES instance runs on the ref mic (delayed by Lb to the beam's
  // alignment); the two echo-suppressed outputs are cross-faded by G = 10 log10(P_ref / P_beam), both measured after
  // the RES (powers smoothed with sw_tau s), so residual echo the beam removes does not count:
  // w = clamp((G - sw_lo) / (sw_hi - sw_lo), 0, 1). A directional interferer the beam cancels raises G.
  const std::string sw = p.str("sw", "none");
  if (sw != "none" && sw != "gain" && sw != "log") throw std::invalid_argument("pipeline: sw must be none|gain|log");
  if (sw != "none" && !res) throw std::invalid_argument("pipeline: sw= needs structure B (bf + res)");
  const double sw_lo = p.num("sw_lo", 1.0), sw_hi = p.num("sw_hi", 3.0), sw_tau = p.num("sw_tau", 2.0);
  const double sw_a = std::exp(-double(B) / (sw_tau * mic.fs()));
  std::unique_ptr<Aec> res2;
  if (sw != "none") {
    res2 = make_aec(tr);
    res2->prepare(StreamInfo{mic.fs(), hop, 1, ref->channels(), nullptr}, pr);
  }
  // fuse=1 (structure B, res=pf): the post-filter (and the switch's ref-mic branch) work on the beamformer's own STFT
  // spectra and the BF synthesises once: one STFT instead of two -> latency La + Lb (one hop less), and no
  // separate pf analysis / synthesis. The switch then cross-fades the two spectra per frame (the overlap-add of the
  // synthesis window smooths the weight change) with powers measured on the post-filtered spectra.
  const bool fuse = p.num("fuse", 0) != 0;
  if (fuse && !(pf && bf && bf->supports_spectral() && res->supports_spectral() && (!res2 || res2->supports_spectral())))
    throw std::invalid_argument("pipeline: fuse=1 needs res=pf after a beamformer with spectral access (mvdr family)");
  std::vector<float> Sb(fuse ? size_t(2 * (B + 1)) : 0), Sr(fuse && res2 ? size_t(2 * (B + 1)) : 0);
  if (fuse) info.latency -= Lr;
  double p_ref = 0.0, p_bf = 0.0, sw_w = p.num("sw_w0", 1.0), sw_wsum = 0.0;
  long sw_n = 0;
  DelayLine dq;
  dq.init(Lb);
  AudioBuf dref(1, B);
  std::vector<std::array<double, 3>> sw_log;  // sample (end of block), G dB, w
  size_t si_idx = 0;
  long n_steer = 0;
  std::vector<std::array<double, 4>> steer_log;   // estimated steering: sample (end of block), az, el, confidence
  RenderAligner align;
  if (!aux.ref_align.empty() && ref) {
    if (aux.ref_delay != 0) throw std::invalid_argument("ref_align and ref_delay are exclusive");
    align.init(aux.ref_align, Params::parse(aux.ref_align_params), mic.fs(), B, R);
  }
  long align_resets = 0;
  Runner runner(mic, ref.get(), hop);
  std::vector<float> out;
  auto st = runner.run(B, info.latency, 1,
                       [&](AudioView in, AudioView r, AudioView o, FrameCtx& ctx) {
                         if (align.enabled()) {   // raw ref mic vs raw render; every echo stage restarts on a move
                           r = align.process(in.ch(aux.ref_mic), r);
                           if (align.changed()) {
                             if (aec) aec->reset();
                             if (res) res->reset();
                             if (res2) res2->reset();
                             ++align_resets;
                           }
                         }
                         AudioView w = work.view();
                         for (int m = 0; m < M; ++m) std::copy(in.ch(m), in.ch(m) + B, w.ch(m));
                         if (pf) for (int m = 0; m < M; ++m) std::copy(w.ch(m), w.ch(m) + B, din.ch(m));
                         if (aec) {
                           aec->push_render(r);
                           aec->process_capture(w, ctx);
                         }
                         if (pf)
                           for (int m = 0; m < M; ++m)
                             for (int n = 0; n < B; ++n) yhat.ch(m)[n] = din.ch(m)[n] - w.ch(m)[n];
                         if (doa) {
                           ctx.doa.clear();
                           doa->process(w, ctx);
                           n_steer += !ctx.doa.empty();
                           if (!ctx.doa.empty())
                             steer_log.push_back({double(ctx.first_sample + B - 1), ctx.doa[0].az_deg, ctx.doa[0].el_deg,
                                                  ctx.doa[0].conf});
                         } else if (bf) {   // oracle track, shifted by the AEC latency (the BF sees the delayed signal)
                           const double last = double(ctx.first_sample + B - 1 - La);
                           while (si_idx + 1 < aux.steer.size() && aux.steer[si_idx + 1][0] <= last) ++si_idx;
                           ctx.oracle_doa = Doa{float(aux.steer[si_idx][1]), float(aux.steer[si_idx][2]), 1.f};
                         }
                         if (fuse) {   // structure B in the BF's STFT domain (see fuse= above)
                           const int K2 = 2 * (B + 1);
                           const float* Yb = bf->process_spectral(w, ctx);
                           std::copy(Yb, Yb + K2, Sb.begin());
                           res->process_spectral(0, Sb.data(), bf->shadow_spectral(0, yhat.view()));
                           if (res2) {
                             const float* Xr = bf->mic_spectrum(aux.ref_mic);
                             std::copy(Xr, Xr + K2, Sr.begin());
                             res2->process_spectral(0, Sr.data(), bf->shadow_mic_spectrum(0, aux.ref_mic));
                             double er = 0.0, eb = 0.0;
                             for (int i = 0; i < K2; ++i) { er += double(Sr[size_t(i)]) * Sr[size_t(i)]; eb += double(Sb[size_t(i)]) * Sb[size_t(i)]; }
                             p_ref = sw_a * p_ref + (1.0 - sw_a) * er / K2;
                             p_bf = sw_a * p_bf + (1.0 - sw_a) * eb / K2;
                             const double G = 10.0 * std::log10((p_ref + 1e-12) / (p_bf + 1e-12));
                             const double w1 = sw == "log" ? 1.0 : std::clamp((G - sw_lo) / std::max(sw_hi - sw_lo, 1e-6), 0.0, 1.0);
                             for (int i = 0; i < K2; ++i) Sb[size_t(i)] = float(w1 * Sb[size_t(i)] + (1.0 - w1) * Sr[size_t(i)]);
                             sw_w = w1; sw_wsum += w1; ++sw_n;
                             if (sw_n % 10 == 0) sw_log.push_back({double(ctx.first_sample + B - 1), G, w1});
                           }
                           bf->synthesize(Sb.data(), o);
                         }
                         if (sw != "none" && !fuse) {   // ref mic before the BF, delayed to the beam's alignment
                           dq.process(w.ch(aux.ref_mic), dref.view().ch(0), B);
                           if (pf) dqy.process(yhat.ch(aux.ref_mic), yref.ch(0), B);   // its echo estimate, same delay
                         }
                         if (!fuse) {
                           if (bf) bf->process(w, o, ctx);
                           else std::copy(w.ch(aux.ref_mic), w.ch(aux.ref_mic) + B, o.ch(0));
                         }
                         if (res && !fuse) {
                           AudioView rd = rdel.view();
                           for (int c = 0; c < R; ++c) rq[size_t(c)].process(r.ch(c), rd.ch(c), B);
                           AudioView rv{rd.ch(0), R, B, rd.stride};
                           AudioView ov{o.ch(0), 1, B, o.stride};
                           if (pf) {
                             bf->process_shadow(0, yhat.view(), ybv);
                             res->set_echo_estimate(&ybv);
                           }
                           res->push_render(rv);
                           res->process_capture(ov, ctx);
                           if (res2) {
                             AudioView dv = dref.view();
                             if (pf) res2->set_echo_estimate(&yrv);
                             res2->push_render(rv);
                             res2->process_capture(dv, ctx);
                             const float* x0 = dv.ch(0);
                             float* y = o.ch(0);
                             double er = 0.0, eb = 0.0;
                             for (int i = 0; i < B; ++i) { er += double(x0[i]) * x0[i]; eb += double(y[i]) * y[i]; }
                             p_ref = sw_a * p_ref + (1.0 - sw_a) * er / B;
                             p_bf = sw_a * p_bf + (1.0 - sw_a) * eb / B;
                             const double G = 10.0 * std::log10((p_ref + 1e-12) / (p_bf + 1e-12));
                             const double w1 = sw == "log" ? 1.0 : std::clamp((G - sw_lo) / std::max(sw_hi - sw_lo, 1e-6), 0.0, 1.0);
                             for (int i = 0; i < B; ++i) {   // linear ramp from the previous block's weight (no clicks)
                               const double wi = sw_w + (w1 - sw_w) * double(i + 1) / B;
                               y[i] = float(wi * y[i] + (1.0 - wi) * x0[i]);
                             }
                             sw_w = w1; sw_wsum += w1; ++sw_n;
                             if (sw_n % 10 == 0) sw_log.push_back({double(ctx.first_sample + B - 1), G, w1});
                           }
                         }
                         if (ns) nsa.process(o.ch(0), [&](float* x, int n) { AudioView v{x, 1, n, n}; ns->process(v, ctx); });
                       },
                       out, mic.length());
  fs::create_directories(out_dir);
  write_wav((out_dir / "out.wav").string(), out.data(), 1, st.out_frames, mic.fs());
  if (doa) {                                 // steering track (input sample index, before the AEC latency shift)
    std::ofstream f(out_dir / "steer.jsonl");
    for (const auto& s : steer_log)
      f << "{\"sample\":" << long(s[0]) << ",\"az_deg\":" << s[1] << ",\"el_deg\":" << s[2] << ",\"conf\":" << s[3] << "}\n";
  }
  if (sw != "none") {
    std::ofstream f(out_dir / "switch.jsonl");
    for (const auto& s : sw_log) f << "{\"sample\":" << long(s[0]) << ",\"gain_db\":" << s[1] << ",\"w\":" << s[2] << "}\n";
  }
  auto obj = [](const Module* m) { return m ? "{" + m->stats_json() + "}" : std::string("null"); };
  info.stats = "\"stages\":{\"aec\":\"" + ta + "\",\"bf\":\"" + tb + "\",\"res\":\"" + tr + "\",\"ns\":\"" + tn +
               "\"},\"latency_aec\":" + std::to_string(La) + ",\"latency_bf\":" + std::to_string(Lb) +
               ",\"latency_res\":" + std::to_string(fuse ? 0 : Lr) + ",\"fused\":" + (fuse ? "true" : "false") + ",\"latency_ns\":" + std::to_string(Ln) +
               ",\"aec_stats\":" + obj(aec.get()) + ",\"bf_stats\":" + obj(bf.get()) + ",\"res_stats\":" + obj(res.get()) +
               ",\"ns_stats\":" + obj(ns.get()) +
               ",\"switch\":\"" + sw + "\",\"switch_w_mean\":" + std::to_string(sw_n ? sw_wsum / sw_n : 1.0) +
               ",\"linear_subtractive\":false";
  std::string extra = doa ? "\"steer_doa\":\"" + aux.steer_doa + "\",\"steer_updates\":" + std::to_string(n_steer) : "";
  if (align.enabled())
    extra += (extra.empty() ? "" : ",") + align.stats_json() + ",\"align_resets\":" + std::to_string(align_resets);
  write_item_json(out_dir, st, B, mic.fs(), hop, info, extra);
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
        } else if (a.task == "pipeline") {
          run_pipeline(a, mic, ref, x, out);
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
