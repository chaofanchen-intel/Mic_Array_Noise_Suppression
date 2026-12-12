// OpenVINO thin wrapper (architecture §7): one class, no multi-framework abstraction.
//  * load() compiles for exactly the requested device; implicit fallback is off unless allow_fallback, so a CPU
//    result is never recorded as NPU. executed_device() reports what actually ran (written to run_item.json).
//  * All tensors are host tensors allocated once in load(); input(i) / output(i) point into them (batch 1, static).
//  * Streaming state: link_state(in, out) binds a state input to the state output of the previous call by swapping
//    the two tensors after every infer() (no copy). reset_states() zeroes them (new file / discontinuity).
//  * Timing: infer() time is accumulated here; pre/post processing time belongs to the calling module.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace mapoc {

class OvModel {
 public:
  OvModel();
  ~OvModel();
  OvModel(const OvModel&) = delete;
  OvModel& operator=(const OvModel&) = delete;

  // device: "CPU" | "GPU" | "NPU"; precision: "f32" | "f16" | "bf16" | "" (device default); threads: CPU only, 0 = default
  // shapes: static shapes for inputs with dynamic dimensions (name -> dims), applied before compilation
  void load(const std::string& path, const std::string& device, const std::string& precision,
            bool allow_fallback = false, int threads = 0,
            const std::map<std::string, std::vector<size_t>>& shapes = {});
  int num_inputs() const;
  int num_outputs() const;
  int find_input(const std::string& name) const;   // -1 if absent
  int find_output(const std::string& name) const;  // -1 if absent
  std::string input_name(int i) const;
  std::string output_name(int i) const;
  size_t input_size(int i) const;   // elements
  size_t output_size(int i) const;
  std::vector<size_t> input_shape(int i) const;
  float* input(int i);
  const float* output(int i) const;          // f32 outputs only
  double output_scalar(int i) const;         // first element of any numeric output (e.g. an integer "delay")
  void link_state(int in, int out);
  void reset_states();
  void infer();  // synchronous
  std::string executed_device() const;
  double compile_ms() const;
  double infer_us_total() const;
  long infer_calls() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace mapoc
