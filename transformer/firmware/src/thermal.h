#pragma once

namespace tg {

struct ThermalParams {
  double d_to_r = 45.0;
  double d_h_r = 25.0;
  double r_loss = 5.0;
  double n_exp = 0.8;
  double m_exp = 0.8;
  double tau_to_s = 1800.0;
};

struct ThermalStepResult {
  double k;
  double d_to_ss;
  double d_to;
  double d_h;
  double theta_h;
  double faa;
  double v_iec;
};

double compute_k(double i_a, double i_rated_a);
double steady_top_oil_rise(double k, const ThermalParams& params);
double hot_spot_rise(double k, const ThermalParams& params);
double ieee_faa(double theta_h_c);
double iec_v(double theta_h_c);
ThermalStepResult thermal_step(
    double k,
    double theta_a_c,
    double d_to_prev,
    double dt_s,
    const ThermalParams& params);

}  // namespace tg
