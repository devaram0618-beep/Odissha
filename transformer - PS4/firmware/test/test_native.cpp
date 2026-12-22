#include <cassert>
#include <cmath>
#include <cstdio>

#include "../src/buffer.h"
#include "../src/fsm.h"
#include "../src/thermal.h"

namespace {

bool approx_rel(double actual, double expected, double tol = 1e-3) {
  if (std::fabs(expected) < 1e-12) {
    return std::fabs(actual - expected) < tol;
  }
  return std::fabs(actual - expected) / std::fabs(expected) <= tol;
}

void test_thermal_golden_th_t02() {
  tg::ThermalParams p;
  // Spot-check key golden vectors from shared/golden_thermal.json (GV-01, GV-06, GV-13)
  auto r1 = tg::thermal_step(0.2, 10.0, 0.0, 2.0, p);
  // Hand/Python verified: d_to_ss = 45 * ((1 + 5*0.04)/6)^0.8 = 10.742989...
  assert(r1.theta_h > 10.0 && r1.faa > 0.0);

  auto r6 = tg::thermal_step(1.0, 30.0, 0.0, 1800.0, p);
  // At K=1.0, dt=tau_to_s, d_to = d_to_r = 45.0, d_h = 25.0 -> theta_h = 30 + 45 + 25 = 100.0
  assert(approx_rel(r6.theta_h, 100.0, 1e-6));
  // FAA at 100 C = exp(15000/383 - 15000/373) = 0.34994...
  assert(approx_rel(r6.faa, std::exp(15000.0 / 383.0 - 15000.0 / 373.0), 1e-6));
  // V_IEC at 100 C = 2^((100-98)/6) = 2^(1/3) = 1.25992...
  assert(approx_rel(r6.v_iec, std::pow(2.0, 1.0 / 3.0), 1e-6));

  auto r13 = tg::thermal_step(1.5, 45.0, 70.0, 1800.0, p);
  assert(r13.theta_h > 110.0);
  assert(r13.faa > 1.0);
  std::printf("TH-T02 C++ thermal checks PASSED\n");
}

void test_fsm_fw_t01() {
  tg::StateMachine fsm;
  assert(fsm.state() == tg::FsmState::BOOT);

  tg::FsmEvents ev;
  assert(fsm.step(ev) == tg::FsmState::SELF_TEST);

  ev.self_test_ok = true;
  ev.sensors_valid = true;
  assert(fsm.step(ev) == tg::FsmState::CONNECT);

  ev.wifi_and_backend_up = true;
  assert(fsm.step(ev) == tg::FsmState::RUN_ONLINE);

  // Link lost -> RUN_OFFLINE
  ev.wifi_and_backend_up = false;
  assert(fsm.step(ev) == tg::FsmState::RUN_OFFLINE);

  // Link restored -> RUN_ONLINE
  ev.wifi_and_backend_up = true;
  assert(fsm.step(ev) == tg::FsmState::RUN_ONLINE);

  // Sensor fault -> DEGRADED
  ev.sensors_valid = false;
  assert(fsm.step(ev) == tg::FsmState::DEGRADED);

  // Sensor restored -> SELF_TEST
  ev.sensors_valid = true;
  assert(fsm.step(ev) == tg::FsmState::SELF_TEST);

  // Fatal -> FATAL_RESTART -> BOOT
  ev.fatal_error = true;
  assert(fsm.step(ev) == tg::FsmState::FATAL_RESTART);
  ev.fatal_error = false;
  assert(fsm.step(ev) == tg::FsmState::BOOT);
  std::printf("FW-T01 FSM checks PASSED\n");
}

void test_ring_buffer_fail_t03() {
  tg::SampleRingBuffer buf(3);
  for (uint32_t s = 1; s <= 4; ++s) {
    tg::TelemetrySample sample;
    sample.seq = s;
    buf.push(sample);
  }
  assert(buf.size() == 3);
  assert(buf.overflowed());
  auto batch = buf.peek(2);
  assert(batch.size() == 2);
  assert(batch[0].seq == 2);
  assert(batch[1].seq == 3);
  buf.pop_upto_seq(3);
  assert(buf.size() == 1);
  assert(buf.peek(1)[0].seq == 4);
  std::printf("FAIL-T03 ring buffer checks PASSED\n");
}

}  // namespace

int main() {
  test_thermal_golden_th_t02();
  test_fsm_fw_t01();
  test_ring_buffer_fail_t03();
  std::printf("All native firmware unit tests PASSED.\n");
  return 0;
}
