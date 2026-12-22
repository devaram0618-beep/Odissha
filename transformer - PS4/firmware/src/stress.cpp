#include "stress.h"

namespace tg {

StressLevel StressClassifier::update(
    bool valid_elec,
    bool valid_body,
    float k,
    float t_body,
    uint32_t now_ms,
    const NodeConfig& cfg) {
  if (!valid_elec || !valid_body) {
    k_elev_active_ = false;
    k_high_active_ = false;
    return StressLevel::LEVEL_INVALID;
  }

  if (k >= cfg.k_high) {
    if (!k_high_active_) {
      k_high_active_ = true;
      k_high_start_ms_ = now_ms;
    }
  } else {
    k_high_active_ = false;
  }

  if (k >= cfg.k_elevated) {
    if (!k_elev_active_) {
      k_elev_active_ = true;
      k_elev_start_ms_ = now_ms;
    }
  } else {
    k_elev_active_ = false;
  }

  bool sustained_high = k_high_active_ && (now_ms - k_high_start_ms_ >= PERSISTENCE_MS);
  bool sustained_elev = k_elev_active_ && (now_ms - k_elev_start_ms_ >= PERSISTENCE_MS);

  if (t_body >= cfg.temp_high_c || sustained_high) {
    return StressLevel::LEVEL_HIGH;
  }
  if (t_body >= cfg.temp_elevated_c || sustained_elev) {
    return StressLevel::LEVEL_ELEVATED;
  }
  return StressLevel::LEVEL_LOW;
}

const char* StressClassifier::level_name(StressLevel lvl) const {
  switch (lvl) {
    case StressLevel::LEVEL_LOW:
      return "LOW";
    case StressLevel::LEVEL_ELEVATED:
      return "ELEVATED";
    case StressLevel::LEVEL_HIGH:
      return "HIGH";
    default:
      return "INVALID";
  }
}

}  // namespace tg
