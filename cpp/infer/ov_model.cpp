#include "infer/ov_model.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>

#include <openvino/openvino.hpp>

namespace mapoc {

struct OvModel::Impl {
  ov::CompiledModel compiled;
  ov::InferRequest req;
  std::vector<ov::Output<const ov::Node>> ins, outs;
  std::vector<std::string> in_names, out_names;  // the model's own port names (compilation can add internal aliases)
  std::vector<ov::Tensor> tin, tout;
  std::vector<std::pair<int, int>> states;
  std::string device, executed;
  double compile_ms = 0, infer_us = 0;
  long calls = 0;
};

static ov::Core& core() {
  static ov::Core c;
  return c;
}

OvModel::OvModel() : p_(std::make_unique<Impl>()) {}
OvModel::~OvModel() = default;

void OvModel::load(const std::string& path, const std::string& device, const std::string& precision,
                   bool allow_fallback, int threads, const std::map<std::string, std::vector<size_t>>& shapes) {
  auto& P = *p_;
  P.device = device;
  ov::AnyMap cfg{ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY)};
  if (!precision.empty() && device != "NPU") {
    const ov::element::Type t = precision == "f32" ? ov::element::f32 : precision == "f16" ? ov::element::f16
                              : precision == "bf16" ? ov::element::bf16 : ov::element::dynamic;
    if (t == ov::element::dynamic) throw std::invalid_argument("OvModel: precision must be f32 | f16 | bf16");
    cfg.emplace(ov::hint::inference_precision(t));
  }
  if (threads > 0 && device == "CPU") cfg.emplace(ov::inference_num_threads(threads));
  // Pinning off. NOTE (OpenVINO 2026.5, hybrid PTL): this does NOT stop the plugin from binding the calling thread to
  // one fixed core during each infer() (hwloc/TBB core-type constraint; core 2 here), so independent processes all
  // share that core. The multi-process runner therefore gives each worker a single-CPU mask (python/mapoc/run.py),
  // which OpenVINO respects.
  if (device == "CPU") cfg.emplace(ov::hint::enable_cpu_pinning(false));
  // NPU turbo on by default: at the real-time cadence (one small infer() every 10 ms) the NPU otherwise drops to a low
  // power state between calls and each call pays the wake-up (measured on DTLN, PTL 358H: paced latency 3.0 -> 1.6 ms,
  // back-to-back unchanged). Costs NPU idle power; MAPOC_NPU_TURBO=0 turns it off (power measurements).
  if (device == "NPU") {
    const char* e = std::getenv("MAPOC_NPU_TURBO");
    const bool turbo = !(e && std::string(e) == "0");
    if (allow_fallback) cfg.emplace(ov::device::properties("NPU", ov::AnyMap{{"NPU_TURBO", turbo}}));
    else cfg.emplace("NPU_TURBO", turbo);
  }
  const std::string dev = allow_fallback ? "AUTO:" + device + ",CPU" : device;
  auto model = core().read_model(path);
  if (!shapes.empty()) {
    std::map<std::string, ov::PartialShape> ps;
    for (const auto& [n, d] : shapes) ps[n] = ov::PartialShape(ov::Shape(d));
    model->reshape(ps);
  }
  const auto t0 = std::chrono::steady_clock::now();
  P.compiled = core().compile_model(model, dev, cfg);
  P.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  P.req = P.compiled.create_infer_request();
  try {
    const auto ed = P.compiled.get_property(ov::execution_devices);
    P.executed.clear();
    for (const auto& d : ed) P.executed += (P.executed.empty() ? "" : "+") + d;
  } catch (const std::exception&) {
    P.executed = device;
  }
  if (!allow_fallback && P.executed.rfind(device, 0) != 0)
    throw std::runtime_error("OvModel: requested " + device + " but executed on " + P.executed);
  P.ins.assign(P.compiled.inputs().begin(), P.compiled.inputs().end());
  P.outs.assign(P.compiled.outputs().begin(), P.compiled.outputs().end());
  // A compiled port can carry extra tensor names (e.g. a state input that is also sliced inside the graph), and
  // get_any_name() may return one of those; report the name the port has in the model as read.
  auto own_names = [](const auto& compiled_ports, const auto& model_ports) {
    std::vector<std::string> r;
    for (const auto& c : compiled_ports) {
      std::string n = c.get_any_name();
      for (const auto& m : model_ports)
        for (const auto& mn : m.get_names())
          if (c.get_names().count(mn)) n = mn;
      r.push_back(n);
    }
    return r;
  };
  P.in_names = own_names(P.ins, model->inputs());
  P.out_names = own_names(P.outs, model->outputs());
  P.tin.clear();
  P.tout.clear();
  for (const auto& i : P.ins) {
    if (i.get_element_type() != ov::element::f32) throw std::runtime_error("OvModel: non-f32 input " + i.get_any_name());
    P.tin.emplace_back(ov::element::f32, i.get_shape());
    std::memset(P.tin.back().data(), 0, P.tin.back().get_byte_size());
  }
  for (const auto& o : P.outs) {
    // non-f32 outputs (e.g. an integer "delay") get a tensor of their own type; output() is then invalid for them
    P.tout.emplace_back(o.get_element_type(), o.get_shape());
    std::memset(P.tout.back().data(), 0, P.tout.back().get_byte_size());
  }
  for (size_t i = 0; i < P.ins.size(); ++i) P.req.set_tensor(P.ins[i], P.tin[i]);
  for (size_t i = 0; i < P.outs.size(); ++i) P.req.set_tensor(P.outs[i], P.tout[i]);
  P.states.clear();
  P.infer_us = 0;
  P.calls = 0;
}

int OvModel::num_inputs() const { return int(p_->ins.size()); }
int OvModel::num_outputs() const { return int(p_->outs.size()); }
int OvModel::find_input(const std::string& name) const {
  for (size_t i = 0; i < p_->ins.size(); ++i)
    if (p_->ins[i].get_names().count(name)) return int(i);
  return -1;
}
int OvModel::find_output(const std::string& name) const {
  for (size_t i = 0; i < p_->outs.size(); ++i)
    if (p_->outs[i].get_names().count(name)) return int(i);
  return -1;
}
std::string OvModel::input_name(int i) const { return p_->in_names[size_t(i)]; }
std::string OvModel::output_name(int i) const { return p_->out_names[size_t(i)]; }
size_t OvModel::input_size(int i) const { return p_->tin[size_t(i)].get_size(); }
size_t OvModel::output_size(int i) const { return p_->tout[size_t(i)].get_size(); }
std::vector<size_t> OvModel::input_shape(int i) const {
  const auto s = p_->tin[size_t(i)].get_shape();
  return {s.begin(), s.end()};
}
float* OvModel::input(int i) { return p_->tin[size_t(i)].data<float>(); }
const float* OvModel::output(int i) const { return p_->tout[size_t(i)].data<const float>(); }
double OvModel::output_scalar(int i) const {
  const auto& t = p_->tout[size_t(i)];
  const auto e = t.get_element_type();
  if (e == ov::element::f32) return t.data<const float>()[0];
  if (e == ov::element::i64) return double(t.data<const int64_t>()[0]);
  if (e == ov::element::i32) return t.data<const int32_t>()[0];
  if (e == ov::element::f16) return float(t.data<const ov::float16>()[0]);
  throw std::runtime_error("OvModel: unsupported output type for " + output_name(i));
}

void OvModel::link_state(int in, int out) {
  auto& P = *p_;
  if (P.tin[size_t(in)].get_shape() != P.tout[size_t(out)].get_shape() ||
      P.tout[size_t(out)].get_element_type() != ov::element::f32)
    throw std::runtime_error("OvModel: state shape/type mismatch " + input_name(in) + " / " + output_name(out));
  P.states.emplace_back(in, out);
}

void OvModel::reset_states() {
  for (auto [i, o] : p_->states) {
    std::memset(p_->tin[size_t(i)].data(), 0, p_->tin[size_t(i)].get_byte_size());
    std::memset(p_->tout[size_t(o)].data(), 0, p_->tout[size_t(o)].get_byte_size());
  }
}

void OvModel::infer() {
  auto& P = *p_;
  const auto t0 = std::chrono::steady_clock::now();
  P.req.infer();
  P.infer_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  ++P.calls;
  // the state just produced becomes the next input: swap the host tensors and rebind (no copy)
  for (auto [i, o] : P.states) {
    std::swap(P.tin[size_t(i)], P.tout[size_t(o)]);
    P.req.set_tensor(P.ins[size_t(i)], P.tin[size_t(i)]);
    P.req.set_tensor(P.outs[size_t(o)], P.tout[size_t(o)]);
  }
}

std::string OvModel::executed_device() const { return p_->executed; }
double OvModel::compile_ms() const { return p_->compile_ms; }
double OvModel::infer_us_total() const { return p_->infer_us; }
long OvModel::infer_calls() const { return p_->calls; }

}  // namespace mapoc
