#!/usr/bin/env python3
"""Generate 20 golden thermal-ageing test vectors in shared/golden_thermal.json (Sec 8.8)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "src"))

from triagegrid_ml.thermal import ThermalParams, equivalent_ageing_factor, thermal_step


def build_vectors() -> dict:
    params = ThermalParams()
    cases = []

    # 15 single-step / steady-or-transient points covering K in [0.2, 1.5], theta_a in [10, 45]
    single_inputs = [
        (0.2, 10.0, 0.0, 2.0),
        (0.4, 20.0, 5.0, 2.0),
        (0.5, 25.0, 10.0, 60.0),
        (0.7, 28.0, 15.0, 120.0),
        (0.85, 30.0, 20.0, 300.0),
        (1.0, 30.0, 0.0, 1800.0),
        (1.0, 35.0, 45.0, 2.0),
        (1.1, 35.0, 45.0, 60.0),
        (1.2, 38.0, 50.0, 120.0),
        (1.25, 40.0, 55.0, 300.0),
        (1.3, 42.0, 60.0, 600.0),
        (1.4, 45.0, 65.0, 900.0),
        (1.5, 45.0, 70.0, 1800.0),
        (0.3, 15.0, 40.0, 300.0),
        (0.95, 32.0, 35.0, 10.0),
    ]
    for idx, (k, theta_a, d_to_prev, dt_s) in enumerate(single_inputs, start=1):
        res = thermal_step(k=k, theta_a_c=theta_a, d_to_prev=d_to_prev, dt_s=dt_s, params=params)
        cases.append(
            {
                "id": f"GV-{idx:02d}",
                "kind": "step",
                "k": k,
                "theta_a_c": theta_a,
                "d_to_prev": d_to_prev,
                "dt_s": dt_s,
                "expected": {
                    "d_to_ss": res.d_to_ss,
                    "d_to": res.d_to,
                    "d_h": res.d_h,
                    "theta_h": res.theta_h,
                    "faa": res.faa,
                    "v_iec": res.v_iec,
                },
            }
        )

    # 5 multi-step sequences (cases GV-16 to GV-20)
    sequences = [
        ("GV-16", [(0.5, 25.0, 60.0), (1.0, 25.0, 60.0), (1.2, 25.0, 60.0)]),
        ("GV-17", [(1.2, 30.0, 120.0), (1.4, 30.0, 120.0), (0.8, 30.0, 120.0)]),
        ("GV-18", [(0.2, 10.0, 300.0), (0.6, 12.0, 300.0), (1.0, 15.0, 300.0)]),
        ("GV-19", [(1.5, 45.0, 30.0), (1.5, 45.0, 30.0), (1.5, 45.0, 30.0)]),
        ("GV-20", [(1.0, 35.0, 2.0), (1.1, 35.0, 2.0), (1.2, 35.0, 2.0), (1.3, 35.0, 2.0)]),
    ]
    for seq_id, steps in sequences:
        d_to_curr = 0.0
        faas: list[float] = []
        dts: list[float] = []
        step_outputs = []
        for k, theta_a, dt_s in steps:
            res = thermal_step(k=k, theta_a_c=theta_a, d_to_prev=d_to_curr, dt_s=dt_s, params=params)
            d_to_curr = res.d_to
            faas.append(res.faa)
            dts.append(dt_s)
            step_outputs.append(
                {
                    "k": k,
                    "theta_a_c": theta_a,
                    "dt_s": dt_s,
                    "d_to": res.d_to,
                    "theta_h": res.theta_h,
                    "faa": res.faa,
                    "v_iec": res.v_iec,
                }
            )
        f_eqa, lol_hours = equivalent_ageing_factor(faas, dts)
        cases.append(
            {
                "id": seq_id,
                "kind": "sequence",
                "d_to_init": 0.0,
                "steps": step_outputs,
                "expected": {"f_eqa": f_eqa, "lol_hours": lol_hours},
            }
        )

    return {
        "schema": "tg.golden_thermal.v1",
        "params": {
            "d_to_r": params.d_to_r,
            "d_h_r": params.d_h_r,
            "r_loss": params.r_loss,
            "n_exp": params.n_exp,
            "m_exp": params.m_exp,
            "tau_to_s": params.tau_to_s,
        },
        "cases": cases,
    }


def main() -> None:
    out_path = ROOT / "shared" / "golden_thermal.json"
    out_path.write_text(json.dumps(build_vectors(), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
