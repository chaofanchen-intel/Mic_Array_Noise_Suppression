// Shared processing loop for single-task evaluation and (later) the assembled pipeline.
// Responsibilities (architecture v2 §5 contract table):
//   * read capture (and render) in hop-sized chunks, adapt to the module's native block size
//     (non-divisible sizes OK), zero-pad at EOF and flush so the output has exactly the input length
//   * compensate the module's latency (output sample n corresponds to input sample n)
//   * render underrun -> zeros + ctx.ref_valid=false for affected blocks, counted in stats
//   * time every block (for perf.csv); no allocation inside the loop when expected length is known
//   * MAPOC_PACE=realtime (environment): blocks are released at their real-time arrival instants (block k is complete
//     at t0 + (k + 1) * block / fs), as from a sound card, instead of back to back. Per block the response time
//     (completion - arrival) is recorded; a block misses its deadline when it is not done before the next block
//     arrives. Shows what back-to-back runs hide: the CPU / NPU idling and changing clocks between blocks.
//   * MAPOC_RT_PRIO=<1..99> (with MAPOC_PACE=realtime): the processing thread asks for SCHED_FIFO at that priority and
//     locks its memory, as a product audio thread would. Needs CAP_SYS_NICE / an rtprio limit (e.g.
//     /etc/security/limits.d: "<user> - rtprio 95", "<user> - memlock unlimited"); without it the run continues at
//     normal priority and RunStats records the refusal (rt_prio = 0, rt_error). Worker threads an inference runtime
//     created earlier keep their own policy, so this covers single-threaded modules (threads=1) completely.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <functional>
#include <vector>

#include <cerrno>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>

#include "core/audio.h"
#include "io/sources.h"

namespace mapoc {

struct RunStats {
  int64_t in_frames = 0, out_frames = 0, blocks = 0;
  int64_t ref_underrun_blocks = 0, ref_short_eof = 0;
  std::vector<float> block_us;  // processing time per block
  bool paced = false;           // MAPOC_PACE=realtime
  std::vector<float> resp_us;   // paced: completion - arrival per block
  int rt_prio = 0;              // SCHED_FIFO priority obtained (MAPOC_RT_PRIO), 0 = normal scheduling
  std::string rt_error;         // why MAPOC_RT_PRIO was not granted
};

// Ask for SCHED_FIFO `prio` on the calling thread and lock memory; returns the priority obtained (0 on refusal).
inline int request_rt_priority(int prio, std::string& err) {
  if (prio < 1 || prio > 99) { err = "MAPOC_RT_PRIO out of range 1..99"; return 0; }
  sched_param sp{};
  sp.sched_priority = prio;
  if (int rc = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp)) {
    err = std::string("SCHED_FIFO refused: ") + std::strerror(rc);
    return 0;
  }
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) err = std::string("mlockall refused: ") + std::strerror(errno);
  return prio;
}

// fn(in [C_in x block], ref [R x block] (channels 0 if none), out [C_out x block], ctx)
using BlockFn = std::function<void(AudioView, AudioView, AudioView, FrameCtx&)>;

class Runner {
 public:
  Runner(CaptureSource& cap, RefSource* ref, int hop) : cap_(cap), ref_(ref), hop_(hop) {}

  RunStats run(int block, int latency, int out_channels, const BlockFn& fn, std::vector<float>& out_planar,
               int64_t expected_frames = 0) {
    block = block > 0 ? block : hop_;
    const int C = cap_.channels(), R = ref_ ? ref_->channels() : 0;
    AudioBuf hop_in(C, hop_), hop_ref(std::max(R, 1), hop_);
    // FIFOs hold < block + hop samples
    const int cap_len = block + hop_;
    AudioBuf fin(C, cap_len), fref(std::max(R, 1), cap_len), blk_in(C, block), blk_ref(std::max(R, 1), block),
        blk_out(out_channels, block);
    std::vector<uint8_t> fvalid(cap_len, 1);
    int fill = 0;
    std::vector<std::vector<float>> out(out_channels);
    for (auto& o : out) o.reserve(size_t(expected_frames + latency + 2 * block + hop_));
    RunStats st;
    st.block_us.reserve(size_t(expected_frames / block + 8));
    const char* pace = std::getenv("MAPOC_PACE");
    st.paced = pace && std::string(pace) == "realtime";
    if (st.paced) st.resp_us.reserve(size_t(expected_frames / block + 8));
    const char* rt = std::getenv("MAPOC_RT_PRIO");
    if (st.paced && rt && *rt) st.rt_prio = request_rt_priority(std::atoi(rt), st.rt_error);
    const int fs = cap_.fs();
    const auto t_start = std::chrono::steady_clock::now();
    FrameCtx ctx;
    ctx.doa.reserve(8);
    bool eof = false;
    int64_t pad_needed = -1;  // zeros still to feed after EOF
    while (true) {
      int n_new = hop_;
      if (!eof) {
        BlockInfo bi = cap_.read(hop_in.view());
        n_new = bi.valid_frames;
        st.in_frames += n_new;
        uint8_t rv = 1;
        if (ref_) {
          BlockInfo rb = ref_->read(AudioView{hop_ref.view().data, R, hop_, hop_});
          if (rb.status == BlockStatus::Underrun) rv = 0;
          if (rb.status == BlockStatus::Eof && rb.valid_frames < n_new) st.ref_short_eof++;
        }
        if (bi.status == BlockStatus::Eof) {
          eof = true;
          // feed enough zeros so that all real samples plus `latency` come out
          const int64_t total_needed = st.in_frames + latency;
          const int64_t processed_or_queued = st.in_frames;  // after appending n_new below
          pad_needed = std::max<int64_t>(0, total_needed - processed_or_queued);
          pad_needed = ((processed_or_queued + pad_needed + block - 1) / block) * block - processed_or_queued;
        }
        append(fin, hop_in, fill, n_new, C);
        append(fref, hop_ref, fill, n_new, R);
        std::fill(fvalid.begin() + fill, fvalid.begin() + fill + n_new, rv);
        fill += n_new;
      } else {
        if (pad_needed <= 0 && fill < block) break;
        const int n = int(std::min<int64_t>(pad_needed, cap_len - fill));
        for (int c = 0; c < C; ++c) std::fill(fin.ch(c) + fill, fin.ch(c) + fill + n, 0.f);
        for (int r = 0; r < R; ++r) std::fill(fref.ch(r) + fill, fref.ch(r) + fill + n, 0.f);
        std::fill(fvalid.begin() + fill, fvalid.begin() + fill + n, 1);
        fill += n;
        pad_needed -= n;
      }
      while (fill >= block) {
        for (int c = 0; c < C; ++c) std::memcpy(blk_in.ch(c), fin.ch(c), sizeof(float) * block);
        for (int r = 0; r < R; ++r) std::memcpy(blk_ref.ch(r), fref.ch(r), sizeof(float) * block);
        ctx.ref_valid = std::all_of(fvalid.begin(), fvalid.begin() + block, [](uint8_t v) { return v != 0; });
        if (ref_ && !ctx.ref_valid) st.ref_underrun_blocks++;
        ctx.first_sample = st.blocks * block;
        ctx.index = st.blocks;
        AudioView rv{blk_ref.view().data, R, block, block};
        std::chrono::steady_clock::time_point arrival{};
        if (st.paced) {
          arrival = t_start + std::chrono::nanoseconds(int64_t((st.blocks + 1) * double(block) * 1e9 / fs));
          std::this_thread::sleep_until(arrival);
        }
        auto t0 = std::chrono::steady_clock::now();
        fn(blk_in.view(), rv, blk_out.view(), ctx);
        auto t1 = std::chrono::steady_clock::now();
        st.block_us.push_back(std::chrono::duration<float, std::micro>(t1 - t0).count());
        if (st.paced) st.resp_us.push_back(std::chrono::duration<float, std::micro>(t1 - arrival).count());
        for (int c = 0; c < out_channels; ++c) out[c].insert(out[c].end(), blk_out.ch(c), blk_out.ch(c) + block);
        shift(fin, block, fill, C);
        shift(fref, block, fill, R);
        std::copy(fvalid.begin() + block, fvalid.begin() + fill, fvalid.begin());
        fill -= block;
        st.blocks++;
      }
      if (eof && pad_needed <= 0 && fill < block) break;
    }
    // latency compensation: out[n] <-> in[n]
    const int64_t N = st.in_frames;
    out_planar.assign(size_t(out_channels) * N, 0.f);
    for (int c = 0; c < out_channels; ++c) {
      const int64_t avail = std::max<int64_t>(0, int64_t(out[c].size()) - latency);
      const int64_t n = std::min(N, avail);
      std::copy(out[c].begin() + latency, out[c].begin() + latency + n, out_planar.begin() + size_t(c) * N);
    }
    st.out_frames = N;
    return st;
  }

 private:
  static void append(AudioBuf& f, AudioBuf& src, int at, int n, int C) {
    for (int c = 0; c < C; ++c) std::memcpy(f.ch(c) + at, src.ch(c), sizeof(float) * n);
  }
  static void shift(AudioBuf& f, int by, int fill, int C) {
    for (int c = 0; c < C; ++c) std::memmove(f.ch(c), f.ch(c) + by, sizeof(float) * (fill - by));
  }
  CaptureSource& cap_;
  RefSource* ref_;
  int hop_;
};

}  // namespace mapoc
