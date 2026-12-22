#pragma once

#include <cstdint>

#include "config.h"

namespace tg {

enum class StressLevel { LEVEL_LOW, LEVEL_ELEVATED, LEVEL_HIGH, LEVEL_INVALID };

class StressClassifier {
 public:
  StressLevel update(
      bool valid_elec,
      bool valid_body,
      float k,
      float t_body,
      uint32_t now_ms,
      const NodeConfig& cfg);

  const char* level_name(StressLevel lvl) const;

 private:
  uint32_t k_elev_start_ms_ = 0;
  uint32_t k_high_start_ms_ = 0;
  bool k_elev_active_ = false;
  bool k_high_active_ = false;
};

}  // namespace tg
