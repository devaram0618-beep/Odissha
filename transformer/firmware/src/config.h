#pragma once

#include <Arduino.h>

#include "thermal.h"

namespace tg {

// Pin assignments (PROPOSED, Section 7.4 — confirm against board silkscreen OD-14)
constexpr int PIN_ONEWIRE_DATA = 4;
constexpr int PIN_I2C_SDA = 21;
constexpr int PIN_I2C_SCL = 22;
constexpr int PIN_UART2_TX = 25;  // To PZEM RX
constexpr int PIN_UART2_RX = 26;  // From PZEM TX via 10k/20k divider
constexpr int PIN_STATUS_LED = 27;
constexpr int PIN_BUTTON = 32;

// Timing constants (Section 8.3)
constexpr uint32_t TASK_PERIOD_MS = 2000;
constexpr uint32_t TELEMETRY_PERIOD_MS = 5000;
constexpr uint32_t WATCHDOG_TIMEOUT_S = 30;
constexpr uint32_t PERSISTENCE_MS = 30000;
constexpr size_t RING_BUFFER_CAPACITY = 2000;
constexpr size_t MAX_BATCH_SIZE = 10;

// Plausibility limits (Section 8.3)
constexpr float MIN_VOLTAGE_V = 80.0f;
constexpr float MAX_VOLTAGE_V = 260.0f;
constexpr float MIN_CURRENT_A = 0.0f;
constexpr float MAX_CURRENT_A = 100.0f;
constexpr float MIN_TEMP_C = -10.0f;
constexpr float MAX_TEMP_C = 125.0f;

struct NodeConfig {
  char node_id[32] = "TG-NODE-01";
  char wifi_ssid[64] = "";
  char wifi_pass[64] = "";
  char backend_url[128] = "http://192.168.43.1:8000/api/v1/telemetry";
  char api_key[64] = "";
  float i_rated_a = 1.0f;
  float k_elevated = 1.0f;
  float k_high = 1.2f;
  float temp_elevated_c = 60.0f;
  float temp_high_c = 75.0f;
  float safe_limit_c = 85.0f;
  ThermalParams thermal;
};

}  // namespace tg
