// One factory function per function; new algorithm = new file + one line here.
#include <stdexcept>

#include "core/module.h"

namespace mapoc {

std::unique_ptr<Aec> make_pbfdaf_aec();

std::unique_ptr<Aec> make_aec(const std::string& type) {
  if (type == "pbfdaf") return make_pbfdaf_aec();
  throw std::invalid_argument("unknown aec type: " + type + " (available: pbfdaf)");
}
std::unique_ptr<DoaEstimator> make_doa(const std::string& type) {
  throw std::invalid_argument("C++ DoA not implemented yet (W3): " + type);
}
std::unique_ptr<Beamformer> make_bf(const std::string& type) {
  throw std::invalid_argument("C++ BF not implemented yet (W3): " + type);
}
std::unique_ptr<NoiseSuppressor> make_ns(const std::string& type) {
  throw std::invalid_argument("C++ NS not implemented yet (W3): " + type);
}

}  // namespace mapoc
