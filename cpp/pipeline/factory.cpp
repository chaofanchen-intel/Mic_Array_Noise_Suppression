// One factory function per function; new algorithm = new file + one line here.
#include <stdexcept>

#include "core/module.h"

namespace mapoc {

std::unique_ptr<Aec> make_pbfdaf_aec(bool vss);
std::unique_ptr<NoiseSuppressor> make_imcra_ns(const std::string& type);
std::unique_ptr<DoaEstimator> make_gcc_doa(const std::string& type);
std::unique_ptr<Beamformer> make_mvdr_bf(const std::string& type);
#ifdef MAPOC_WITH_SPEEX
std::unique_ptr<Aec> make_speex_mdf_aec();
std::unique_ptr<NoiseSuppressor> make_speex_ns();
#endif
#ifdef MAPOC_WITH_OPENVINO
std::unique_ptr<NoiseSuppressor> make_omz_ns(const std::string& type);
std::unique_ptr<NoiseSuppressor> make_gtcrn_ns();
std::unique_ptr<Aec> make_ms_aec_onnx();
std::unique_ptr<Aec> make_dtln_aec();
#endif
#ifdef MAPOC_WITH_WEBRTC
std::unique_ptr<Aec> make_webrtc_aec3();
std::unique_ptr<NoiseSuppressor> make_webrtc_ns();
#endif

std::unique_ptr<Aec> make_cascade_aec();

std::unique_ptr<Aec> make_aec(const std::string& type) {
  if (type == "cascade") return make_cascade_aec();          // linear AEC + residual-echo stage
  if (type == "pbfdaf") return make_pbfdaf_aec(false);       // smoke only (fixed step)
  if (type == "pbfdaf_vss") return make_pbfdaf_aec(true);    // W3 baseline
#ifdef MAPOC_WITH_SPEEX
  if (type == "speex_mdf") return make_speex_mdf_aec();
#endif
#ifdef MAPOC_WITH_WEBRTC
  if (type == "webrtc_aec3") return make_webrtc_aec3();
#endif
#ifdef MAPOC_WITH_OPENVINO
  if (type == "ms_aec_icassp2022") return make_ms_aec_onnx();
  if (type == "dtln_aec") return make_dtln_aec();
#endif
  throw std::invalid_argument("unknown aec type: " + type +
                              " (pbfdaf | pbfdaf_vss | speex_mdf | webrtc_aec3 | ms_aec_icassp2022 | dtln_aec | cascade)");
}
std::unique_ptr<DoaEstimator> make_doa(const std::string& type) {
  if (auto d = make_gcc_doa(type)) return d;
  throw std::invalid_argument("unknown doa type: " + type + " (srp_phat | gcc_phat)");
}
std::unique_ptr<Beamformer> make_bf(const std::string& type) {
  if (auto b = make_mvdr_bf(type)) return b;
  throw std::invalid_argument("unknown bf type: " + type + " (das | mpdr)");
}
std::unique_ptr<NoiseSuppressor> make_ns(const std::string& type) {
  if (auto n = make_imcra_ns(type)) return n;
#ifdef MAPOC_WITH_SPEEX
  if (type == "speex_ns") return make_speex_ns();
#endif
#ifdef MAPOC_WITH_WEBRTC
  if (type == "webrtc_ns") return make_webrtc_ns();
#endif
#ifdef MAPOC_WITH_OPENVINO
  if (auto n = make_omz_ns(type)) return n;
  if (type == "gtcrn") return make_gtcrn_ns();
#endif
  throw std::invalid_argument("unknown ns type: " + type +
                              " (omlsa | lsa | wiener | speex_ns | webrtc_ns | denseunet_ll | dfn3 | gtcrn)");
}

}  // namespace mapoc
