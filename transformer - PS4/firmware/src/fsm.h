#pragma once

namespace tg {

enum class FsmState {
  BOOT,
  SELF_TEST,
  CONNECT,
  RUN_ONLINE,
  RUN_OFFLINE,
  DEGRADED,
  CALIBRATE,
  FATAL_RESTART
};

struct FsmEvents {
  bool self_test_ok = false;
  bool sensors_valid = false;
  bool wifi_and_backend_up = false;
  bool connect_timeout_30s = false;
  bool enter_calibrate = false;
  bool exit_calibrate = false;
  bool fatal_error = false;
};

class StateMachine {
 public:
  FsmState state() const { return state_; }
  const char* state_name() const;
  FsmState step(const FsmEvents& ev);

 private:
  FsmState state_ = FsmState::BOOT;
  FsmState prev_state_ = FsmState::RUN_OFFLINE;
};

}  // namespace tg
