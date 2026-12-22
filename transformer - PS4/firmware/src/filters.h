#pragma once

namespace tg {

class Median3Filter {
 public:
  float update(float sample);
  void reset();

 private:
  float buf_[3] = {0.0f, 0.0f, 0.0f};
  int count_ = 0;
  int idx_ = 0;
};

class EmaFilter {
 public:
  explicit EmaFilter(float alpha = 0.3f) : alpha_(alpha) {}
  float update(float sample);
  void reset();

 private:
  float alpha_;
  bool initialized_ = false;
  float value_ = 0.0f;
};

bool is_plausible_voltage(float v);
bool is_plausible_current(float i, float max_i);
bool is_plausible_temp(float t);

}  // namespace tg
