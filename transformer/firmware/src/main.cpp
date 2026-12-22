#include <Arduino.h>
#include <ArduinoJson.h>
#include <DallasTemperature.h>
#include <HTTPClient.h>
#include <LittleFS.h>
#include <OneWire.h>
#include <PZEM004Tv30.h>
#include <Preferences.h>
#include <WiFi.h>
#include <esp_task_wdt.h>
#include <time.h>

#include "buffer.h"
#include "config.h"
#include "filters.h"
#include "fsm.h"
#include "stress.h"
#include "thermal.h"

namespace {

tg::NodeConfig g_cfg;
Preferences g_prefs;
HardwareSerial g_pzem_serial(2);
PZEM004Tv30 g_pzem(g_pzem_serial, tg::PIN_UART2_RX, tg::PIN_UART2_TX);
OneWire g_one_wire(tg::PIN_ONEWIRE_DATA);
DallasTemperature g_sensors(&g_one_wire);

DeviceAddress g_body_addr;
DeviceAddress g_amb_addr;
bool g_has_body_addr = false;
bool g_has_amb_addr = false;

tg::Median3Filter g_body_filter;
tg::Median3Filter g_amb_filter;
tg::EmaFilter g_current_ema(0.3f);
tg::StressClassifier g_stress;
tg::SampleRingBuffer g_buffer(tg::RING_BUFFER_CAPACITY);
tg::StateMachine g_fsm;

char g_boot_id[16] = {0};
uint32_t g_seq = 0;
double g_d_to_prev = 0.0;
uint32_t g_last_task_ms = 0;
uint32_t g_last_post_ms = 0;
uint32_t g_last_led_ms = 0;
uint32_t g_last_pzem_probe_ms = 0;
uint8_t g_pzem_fail_streak = 0;
bool g_last_over_safe = false;
uint32_t g_connect_start_ms = 0;
uint32_t g_backoff_ms = 1000;
uint32_t g_next_retry_ms = 0;

void load_config() {
  g_prefs.begin("triagegrid", false);
  String ssid = g_prefs.getString("wifi_ssid", "");
  String pass = g_prefs.getString("wifi_pass", "");
  String url = g_prefs.getString("backend_url", g_cfg.backend_url);
  String key = g_prefs.getString("api_key", "");
  String nid = g_prefs.getString("node_id", g_cfg.node_id);

  strncpy(g_cfg.wifi_ssid, ssid.c_str(), sizeof(g_cfg.wifi_ssid) - 1);
  strncpy(g_cfg.wifi_pass, pass.c_str(), sizeof(g_cfg.wifi_pass) - 1);
  strncpy(g_cfg.backend_url, url.c_str(), sizeof(g_cfg.backend_url) - 1);
  strncpy(g_cfg.api_key, key.c_str(), sizeof(g_cfg.api_key) - 1);
  strncpy(g_cfg.node_id, nid.c_str(), sizeof(g_cfg.node_id) - 1);
  g_cfg.i_rated_a = g_prefs.getFloat("i_rated", 1.0f);
}

void discover_probes() {
  g_sensors.begin();
  uint8_t count = g_sensors.getDeviceCount();
  g_has_body_addr = g_sensors.getAddress(g_body_addr, 0);
  g_has_amb_addr = g_sensors.getAddress(g_amb_addr, 1);
  if (g_has_body_addr) g_sensors.setResolution(g_body_addr, 12);
  if (g_has_amb_addr) g_sensors.setResolution(g_amb_addr, 12);
  Serial.printf("1-Wire devices found=%u (body=%d amb=%d)\r\n", count, g_has_body_addr, g_has_amb_addr);
}

void format_timestamp(char* out_ts, size_t out_len, char* out_src, size_t src_len) {
  struct tm timeinfo;
  if (getLocalTime(&timeinfo, 10)) {
    strftime(out_ts, out_len, "%Y-%m-%dT%H:%M:%SZ", &timeinfo);
    strncpy(out_src, "ntp", src_len - 1);
  } else {
    snprintf(out_ts, out_len, "1970-01-01T00:00:%02luZ", (unsigned long)((millis() / 1000) % 60));
    strncpy(out_src, "uptime", src_len - 1);
  }
}

bool post_batch() {
  if (WiFi.status() != WL_CONNECTED || g_buffer.size() == 0) {
    return false;
  }
  auto batch = g_buffer.peek(tg::MAX_BATCH_SIZE);
  if (batch.empty()) {
    return true;
  }

  JsonDocument doc;
  doc["schema"] = "tg.telemetry.v1";
  doc["node_id"] = g_cfg.node_id;
  doc["fw_version"] = TG_FW_VERSION;
  doc["boot_id"] = g_boot_id;
  doc["rssi"] = WiFi.RSSI();
  JsonArray arr = doc["samples"].to<JsonArray>();

  for (const auto& s : batch) {
    JsonObject o = arr.add<JsonObject>();
    o["seq"] = s.seq;
    o["ts"] = s.ts;
    o["ts_src"] = s.ts_src;
    o["uptime_ms"] = s.uptime_ms;
    o["v"] = s.v;
    o["i"] = s.i;
    o["p"] = s.p;
    o["pf"] = s.pf;
    o["f"] = s.f;
    o["e_wh"] = s.e_wh;
    o["t_body"] = s.t_body;
    o["t_amb"] = s.t_amb;
    o["k"] = s.k;
    o["faa"] = s.faa;
    o["theta_h"] = s.theta_h;
    JsonObject vobj = o["valid"].to<JsonObject>();
    vobj["elec"] = s.valid_elec;
    vobj["body"] = s.valid_body;
    vobj["amb"] = s.valid_amb;
    JsonArray fl = o["flags"].to<JsonArray>();
    if (s.over_safe_limit) fl.add("OVER_SAFE_LIMIT");
    if (g_buffer.overflowed()) fl.add("BUFFER_OVERFLOW");
  }

  String body;
  serializeJson(doc, body);

  HTTPClient http;
  http.setConnectTimeout(3000);
  http.setTimeout(5000);
  http.begin(g_cfg.backend_url);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-API-Key", g_cfg.api_key);
  int code = http.POST(body);
  String resp = http.getString();
  http.end();

  if (code == 202) {
    JsonDocument rdoc;
    if (!deserializeJson(rdoc, resp) && rdoc["acked_upto_seq"].is<uint32_t>()) {
      g_buffer.pop_upto_seq(rdoc["acked_upto_seq"].as<uint32_t>());
      g_buffer.clear_overflow_flag();
    }
    g_backoff_ms = 1000;
    return true;
  }
  return false;
}

void handle_serial() {
  if (!Serial.available()) return;
  String cmd = Serial.readStringUntil('\n');
  cmd.trim();
  if (cmd == "help") {
    Serial.println("Commands: help, status, selftest, reboot");
  } else if (cmd == "status") {
    Serial.printf("state=%s seq=%lu buf=%u wifi=%d\n", g_fsm.state_name(),
                  (unsigned long)g_seq, (unsigned)g_buffer.size(), (int)WiFi.status());
  } else if (cmd == "selftest") {
    float v = g_pzem.voltage();
    Serial.printf("pzem_v=%.2f body_probe=%d amb_probe=%d\n", v, g_has_body_addr, g_has_amb_addr);
  } else if (cmd == "reboot") {
    ESP.restart();
  }
}

}  // namespace

void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println("\n=== TriageGrid DT Health Node Booting ===");
  pinMode(tg::PIN_STATUS_LED, OUTPUT);
  pinMode(tg::PIN_BUTTON, INPUT_PULLUP);
  esp_task_wdt_config_t wdt_cfg = {
      .timeout_ms = tg::WATCHDOG_TIMEOUT_S * 1000,
      .idle_core_mask = 0,
      .trigger_panic = true,
  };
  esp_task_wdt_reconfigure(&wdt_cfg);
  esp_task_wdt_add(nullptr);

  if (!LittleFS.begin(false)) {
    Serial.println("LittleFS not mounted (RAM ring buffer active).");
  }
  load_config();
  snprintf(g_boot_id, sizeof(g_boot_id), "%08lx", (unsigned long)esp_random());

  g_pzem_serial.begin(9600, SERIAL_8N1, tg::PIN_UART2_RX, tg::PIN_UART2_TX);
  discover_probes();
  Serial.printf("Probes: body=%d amb=%d | Type 'help', 'status', 'selftest'\n",
                g_has_body_addr, g_has_amb_addr);

  if (strlen(g_cfg.wifi_ssid) > 0) {
    WiFi.mode(WIFI_STA);
    WiFi.begin(g_cfg.wifi_ssid, g_cfg.wifi_pass);
    configTime(0, 0, "pool.ntp.org");
  }
  g_connect_start_ms = millis();
  g_fsm.step(tg::FsmEvents{});  // BOOT -> SELF_TEST
}

void loop() {
  esp_task_wdt_reset();
  handle_serial();

  uint32_t now = millis();

  // Fast non-blocking LED status blink (200 ms on alarm, steady ON otherwise)
  if (g_last_over_safe) {
    if (now - g_last_led_ms >= 200) {
      g_last_led_ms = now;
      digitalWrite(tg::PIN_STATUS_LED, !digitalRead(tg::PIN_STATUS_LED));
    }
  } else {
    digitalWrite(tg::PIN_STATUS_LED, HIGH);
  }

  if (now - g_last_task_ms < tg::TASK_PERIOD_MS) {
    delay(20);
    return;
  }
  g_last_task_ms = now;

  tg::TelemetrySample sample;
  sample.seq = ++g_seq;
  sample.uptime_ms = now;
  format_timestamp(sample.ts, sizeof(sample.ts), sample.ts_src, sizeof(sample.ts_src));

  float v = NAN, cur = NAN, p = NAN, pf = NAN, freq = NAN, en = NAN;
  bool should_poll_pzem = (g_pzem_fail_streak < 3) || (now - g_last_pzem_probe_ms >= 10000);
  if (should_poll_pzem) {
    g_last_pzem_probe_ms = now;
    v = g_pzem.voltage();
    if (!isnan(v)) {
      g_pzem_fail_streak = 0;
      cur = g_pzem.current();
      p = g_pzem.power();
      pf = g_pzem.pf();
      freq = g_pzem.frequency();
      en = g_pzem.energy();
    } else if (g_pzem_fail_streak < 255) {
      g_pzem_fail_streak++;
    }
  }
  sample.valid_elec = tg::is_plausible_voltage(v) && tg::is_plausible_current(cur, 100.0f);
  if (sample.valid_elec) {
    sample.v = v;
    sample.i = g_current_ema.update(cur);
    sample.p = isnan(p) ? 0.0f : p;
    sample.pf = isnan(pf) ? 0.0f : pf;
    sample.f = isnan(freq) ? 50.0f : freq;
    sample.e_wh = isnan(en) ? 0.0f : en * 1000.0f;
    sample.k = static_cast<float>(tg::compute_k(sample.i, g_cfg.i_rated_a));
  }

  g_sensors.requestTemperatures();
  float tb = g_has_body_addr ? g_sensors.getTempC(g_body_addr) : DEVICE_DISCONNECTED_C;
  float ta = g_has_amb_addr ? g_sensors.getTempC(g_amb_addr) : DEVICE_DISCONNECTED_C;
  sample.valid_body = tg::is_plausible_temp(tb);
  sample.valid_amb = tg::is_plausible_temp(ta);
  if (sample.valid_body) sample.t_body = g_body_filter.update(tb);
  if (sample.valid_amb) sample.t_amb = g_amb_filter.update(ta);

  if (sample.valid_elec && sample.valid_body && sample.valid_amb) {
    auto step = tg::thermal_step(
        sample.k, sample.t_amb, g_d_to_prev, tg::TASK_PERIOD_MS / 1000.0, g_cfg.thermal);
    g_d_to_prev = step.d_to;
    sample.theta_h = static_cast<float>(step.theta_h);
    sample.faa = static_cast<float>(step.faa);
  }
  sample.over_safe_limit = sample.valid_body && (sample.t_body >= g_cfg.safe_limit_c);
  g_buffer.push(sample);

  g_stress.update(sample.valid_elec, sample.valid_body, sample.k, sample.t_body, now, g_cfg);

  tg::FsmEvents ev;
  ev.sensors_valid = sample.valid_elec && sample.valid_body && sample.valid_amb;
  ev.self_test_ok = ev.sensors_valid;
  ev.wifi_and_backend_up = (WiFi.status() == WL_CONNECTED);
  ev.connect_timeout_30s = (now - g_connect_start_ms >= 30000);
  g_fsm.step(ev);

  Serial.printf(
      "[seq=%lu state=%s] t_body=%.2f(raw=%.1f ok=%d) t_amb=%.2f(raw=%.1f ok=%d) v=%.1f i=%.2f(ok=%d) buf=%u%s\r\n",
      (unsigned long)sample.seq,
      g_fsm.state_name(),
      sample.t_body,
      tb,
      sample.valid_body,
      sample.t_amb,
      ta,
      sample.valid_amb,
      sample.v,
      sample.i,
      sample.valid_elec,
      (unsigned)g_buffer.size(),
      sample.over_safe_limit ? " [ALARM: OVER_SAFE_LIMIT]" : "");

  if (g_fsm.state() == tg::FsmState::RUN_ONLINE && now - g_last_post_ms >= tg::TELEMETRY_PERIOD_MS &&
      now >= g_next_retry_ms) {
    g_last_post_ms = now;
    if (!post_batch()) {
      g_next_retry_ms = now + g_backoff_ms;
      g_backoff_ms = min<uint32_t>(g_backoff_ms * 2, 30000);
    }
  }

  g_last_over_safe = sample.over_safe_limit;
}
