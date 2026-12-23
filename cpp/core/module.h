// Per-function module interfaces (architecture v2 §5) with the review additions:
//  * Aec exposes its linear echo estimate (needed by RES / post-filters after BF in structure A).
//  * Every module reports latency and native block length; the runner adapts block sizes.
#pragma once
#include <memory>
#include <string>

#include "core/audio.h"

namespace mapoc {

struct Module {
  virtual ~Module() = default;
  virtual void prepare(const StreamInfo& s, const Params& p) = 0;  // allocate everything here
  virtual void reset() = 0;                                        // new file / discontinuity
  virtual int block_samples() const = 0;                           // native block; 0 = any hop
  virtual int latency_samples() const = 0;                         // block + look-ahead (output shift)
  virtual std::string name() const = 0;
  // Extra per-item facts for run_item.json, as JSON object members without braces (e.g. "\"resets\":0").
  // Called outside the processing loop. Used for effective C/R, internal resets, clipping, etc.
  virtual std::string stats_json() const { return ""; }
};

struct Aec : Module {
  // Render and capture arrive as separate streams (WebRTC APM / SOF style).
  virtual void push_render(const AudioView& ref) = 0;
  // In place on C channels (C = M per-mic AEC; C = 1 after BF in structure B).
  virtual void process_capture(AudioView mic, FrameCtx& ctx) = 0;
  // Optional: linear echo estimate of the last block, C channels (nullptr if unsupported).
  virtual const AudioView* echo_estimate() const { return nullptr; }
  virtual bool linear_subtractive() const { return false; }
  // Post-filter RES stages (type "pf") need the preceding linear stage's echo estimate, aligned with their capture
  // input: the host points this at a C-channel view before every process_capture() call.
  virtual bool needs_echo_estimate() const { return false; }
  virtual void set_echo_estimate(const AudioView* /*yhat*/) {}
};

struct DoaEstimator : Module {
  virtual void process(const AudioView& mic, FrameCtx& ctx) = 0;  // writes ctx.doa
};

struct Beamformer : Module {  // M -> 1; steering from ctx.oracle_doa or ctx.doa
  virtual void process(const AudioView& mic, AudioView out, FrameCtx& ctx) = 0;
  // Shadow filtering (report §6.1.2): apply exactly the weights of the last process() call to another
  // M-channel signal (a truth component). Stream `idx` < Params "shadows" keeps its own STFT state.
  virtual bool supports_shadow() const { return false; }
  virtual void process_shadow(int /*idx*/, const AudioView& /*in*/, AudioView /*out*/) {}
  virtual float mean_wng_db() const { return 0.f; }
  // Oracle noise statistics (upper-bound experiments only): the host feeds the true noise component of the
  // block BEFORE process() when wants_oracle_noise() is true.
  virtual bool wants_oracle_noise() const { return false; }
  virtual void push_noise(const AudioView& /*noise*/) {}
};

struct NoiseSuppressor : Module {
  virtual void process(AudioView io, FrameCtx& ctx) = 0;  // in place, 1 or C channels
};

std::unique_ptr<Aec> make_aec(const std::string& type);
std::unique_ptr<DoaEstimator> make_doa(const std::string& type);
std::unique_ptr<Beamformer> make_bf(const std::string& type);
std::unique_ptr<NoiseSuppressor> make_ns(const std::string& type);

}  // namespace mapoc
