#include "fsm.h"

namespace tg {

const char* StateMachine::state_name() const {
  switch (state_) {
    case FsmState::BOOT:
      return "BOOT";
    case FsmState::SELF_TEST:
      return "SELF_TEST";
    case FsmState::CONNECT:
      return "CONNECT";
    case FsmState::RUN_ONLINE:
      return "RUN_ONLINE";
    case FsmState::RUN_OFFLINE:
      return "RUN_OFFLINE";
    case FsmState::DEGRADED:
      return "DEGRADED";
    case FsmState::CALIBRATE:
      return "CALIBRATE";
    case FsmState::FATAL_RESTART:
      return "FATAL_RESTART";
  }
  return "UNKNOWN";
}

FsmState StateMachine::step(const FsmEvents& ev) {
  if (ev.fatal_error) {
    state_ = FsmState::FATAL_RESTART;
    return state_;
  }

  switch (state_) {
    case FsmState::BOOT:
      state_ = FsmState::SELF_TEST;
      break;

    case FsmState::SELF_TEST:
      if (ev.self_test_ok) {
        state_ = FsmState::CONNECT;
      } else {
        state_ = FsmState::DEGRADED;
      }
      break;

    case FsmState::CONNECT:
      if (!ev.sensors_valid) {
        state_ = FsmState::DEGRADED;
      } else if (ev.wifi_and_backend_up) {
        state_ = FsmState::RUN_ONLINE;
      } else if (ev.connect_timeout_30s) {
        state_ = FsmState::RUN_OFFLINE;
      }
      break;

    case FsmState::RUN_ONLINE:
      if (ev.enter_calibrate) {
        prev_state_ = state_;
        state_ = FsmState::CALIBRATE;
      } else if (!ev.sensors_valid) {
        state_ = FsmState::DEGRADED;
      } else if (!ev.wifi_and_backend_up) {
        state_ = FsmState::RUN_OFFLINE;
      }
      break;

    case FsmState::RUN_OFFLINE:
      if (ev.enter_calibrate) {
        prev_state_ = state_;
        state_ = FsmState::CALIBRATE;
      } else if (!ev.sensors_valid) {
        state_ = FsmState::DEGRADED;
      } else if (ev.wifi_and_backend_up) {
        state_ = FsmState::RUN_ONLINE;
      }
      break;

    case FsmState::DEGRADED:
      if (ev.sensors_valid) {
        state_ = FsmState::SELF_TEST;
      }
      break;

    case FsmState::CALIBRATE:
      if (ev.exit_calibrate) {
        state_ = prev_state_;
      }
      break;

    case FsmState::FATAL_RESTART:
      state_ = FsmState::BOOT;
      break;
  }
  return state_;
}

}  // namespace tg
