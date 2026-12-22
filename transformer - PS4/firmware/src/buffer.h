#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tg {

struct TelemetrySample {
  uint32_t seq = 0;
  char ts[32] = {0};
  char ts_src[12] = "uptime";
  uint32_t uptime_ms = 0;
  float v = 0.0f;
  float i = 0.0f;
  float p = 0.0f;
  float pf = 0.0f;
  float f = 0.0f;
  float e_wh = 0.0f;
  float t_body = 0.0f;
  float t_amb = 0.0f;
  float k = 0.0f;
  float faa = 0.0f;
  float theta_h = 0.0f;
  bool valid_elec = false;
  bool valid_body = false;
  bool valid_amb = false;
  bool over_safe_limit = false;
};

class SampleRingBuffer {
 public:
  explicit SampleRingBuffer(size_t capacity = 2000);

  bool push(const TelemetrySample& sample);
  std::vector<TelemetrySample> peek(size_t max_count) const;
  void pop_upto_seq(uint32_t acked_seq);
  size_t size() const { return items_.size(); }
  bool overflowed() const { return overflowed_; }
  void clear_overflow_flag() { overflowed_ = false; }

 private:
  size_t capacity_;
  std::vector<TelemetrySample> items_;
  bool overflowed_ = false;
};

}  // namespace tg
