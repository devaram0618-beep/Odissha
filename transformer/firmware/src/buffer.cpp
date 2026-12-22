#include "buffer.h"

#include <algorithm>

namespace tg {

SampleRingBuffer::SampleRingBuffer(size_t capacity) : capacity_(capacity) {
  items_.reserve(std::min<size_t>(capacity, 64));
}

bool SampleRingBuffer::push(const TelemetrySample& sample) {
  if (items_.size() >= capacity_) {
    items_.erase(items_.begin());
    overflowed_ = true;
  }
  items_.push_back(sample);
  return !overflowed_;
}

std::vector<TelemetrySample> SampleRingBuffer::peek(size_t max_count) const {
  size_t n = std::min(max_count, items_.size());
  return std::vector<TelemetrySample>(items_.begin(), items_.begin() + n);
}

void SampleRingBuffer::pop_upto_seq(uint32_t acked_seq) {
  while (!items_.empty() && items_.front().seq <= acked_seq) {
    items_.erase(items_.begin());
  }
}

}  // namespace tg
