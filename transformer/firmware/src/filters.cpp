#include "filters.h"

#include <algorithm>
#include <cmath>

#include "config.h"

namespace tg {

float Median3Filter::update(float sample) {
  buf_[idx_] = sample;
  idx_ = (idx_ + 1) % 3;
  if (count_ < 3) {
    count_++;
  }
  if (count_ == 1) {
    return buf_[0];
  }
  if (count_ == 2) {
    return 0.5f * (buf_[0] + buf_[1]);
  }
  float a = buf_[0], b = buf_[1], c = buf_[2];
  if (a > b) std::swap(a, b);
  if (b > c) std::swap(b, c);
  if (a > b) std::swap(a, b);
  return b;
}

void Median3Filter::reset() {
  count_ = 0;
  idx_ = 0;
}

float EmaFilter::update(float sample) {
  if (!initialized_) {
    value_ = sample;
    initialized_ = true;
  } else {
    value_ = alpha_ * sample + (1.0f - alpha_) * value_;
  }
  return value_;
}

void EmaFilter::reset() {
  initialized_ = false;
  value_ = 0.0f;
}

bool is_plausible_voltage(float v) {
  return !std::isnan(v) && v >= MIN_VOLTAGE_V && v <= MAX_VOLTAGE_V;
}

bool is_plausible_current(float i, float max_i) {
  return !std::isnan(i) && i >= MIN_CURRENT_A && i <= max_i;
}

bool is_plausible_temp(float t) {
  return !std::isnan(t) && t > -120.0f && t >= MIN_TEMP_C && t <= MAX_TEMP_C;
}

}  // namespace tg
