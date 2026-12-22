#include "thermal.h"

#include <algorithm>
#include <cmath>

namespace tg {

double compute_k(double i_a, double i_rated_a) {
  if (i_rated_a <= 0.0 || i_a < 0.0) {
    return 0.0;
  }
  return i_a / i_rated_a;
}

double steady_top_oil_rise(double k, const ThermalParams& params) {
  double ratio = (1.0 + params.r_loss * (k * k)) / (1.0 + params.r_loss);
  return params.d_to_r * std::pow(ratio, params.n_exp);
}

double hot_spot_rise(double k, const ThermalParams& params) {
  if (k <= 0.0) {
    return 0.0;
  }
  return params.d_h_r * std::pow(k, 2.0 * params.m_exp);
}

double ieee_faa(double theta_h_c) {
  return std::exp(15000.0 / 383.0 - 15000.0 / (theta_h_c + 273.0));
}

double iec_v(double theta_h_c) {
  return std::pow(2.0, (theta_h_c - 98.0) / 6.0);
}

ThermalStepResult thermal_step(
    double k,
    double theta_a_c,
    double d_to_prev,
    double dt_s,
    const ThermalParams& params) {
  double d_to_ss = steady_top_oil_rise(k, params);
  double alpha = std::min(1.0, dt_s / params.tau_to_s);
  double d_to = d_to_prev + alpha * (d_to_ss - d_to_prev);
  double d_h = hot_spot_rise(k, params);
  double theta_h = theta_a_c + d_to + d_h;

  ThermalStepResult out;
  out.k = k;
  out.d_to_ss = d_to_ss;
  out.d_to = d_to;
  out.d_h = d_h;
  out.theta_h = theta_h;
  out.faa = ieee_faa(theta_h);
  out.v_iec = iec_v(theta_h);
  return out;
}

}  // namespace tg
