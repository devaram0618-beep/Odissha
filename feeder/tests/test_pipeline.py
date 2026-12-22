"""Automated unit and integration tests for FeederCast."""

from __future__ import annotations

import os
import py_compile
import unittest
import numpy as np
import pandas as pd

from app.api import get_flags, get_forecast, get_hierarchy, get_peaks
from src.calendar import OCT_2025_FESTIVAL_DATES, build_calendar_df
from src.cost import compute_annual_savings, interpolate_quantile, newsvendor_tau
from src.reconcile import aggregate_hierarchy


class TestFeederCast(unittest.TestCase):
    def test_calendar_festival_dates(self):
        cal = build_calendar_df("2025-09-25", "2026-11-15")
        self.assertFalse(cal.isna().any().any())
        # 2025 Dussehra = Oct 2; Diwali = Oct 21
        d25_duss = cal.loc[cal["date"] == pd.Timestamp("2025-10-02").date()].iloc[0]
        self.assertEqual(int(d25_duss["is_durga_puja"]), 1)
        d25_diw = cal.loc[cal["date"] == pd.Timestamp("2025-10-21").date()].iloc[0]
        self.assertEqual(int(d25_diw["is_diwali"]), 1)
        # 2026 Dussehra = Oct 20; no Diwali in Oct 2026 (Diwali = Nov 8)
        d26_duss = cal.loc[cal["date"] == pd.Timestamp("2026-10-20").date()].iloc[0]
        self.assertEqual(int(d26_duss["is_durga_puja"]), 1)
        oct26 = cal[(pd.to_datetime(cal["date"]) >= "2026-10-01") & (pd.to_datetime(cal["date"]) <= "2026-10-31")]
        self.assertEqual(int(oct26["is_diwali"].sum()), 0)
        self.assertEqual(len(OCT_2025_FESTIVAL_DATES), 7)

    def test_cost_newsvendor_and_interpolation(self):
        self.assertAlmostEqual(newsvendor_tau(6.0, 4.0), 0.60)
        self.assertAlmostEqual(newsvendor_tau(0.0, 0.0), 0.50)
        q_preds = {
            0.10: np.array([1.0], dtype=np.float32),
            0.25: np.array([2.0], dtype=np.float32),
            0.50: np.array([4.0], dtype=np.float32),
            0.75: np.array([6.0], dtype=np.float32),
            0.90: np.array([8.0], dtype=np.float32),
        }
        val_625 = float(interpolate_quantile(q_preds, 0.625)[0])
        self.assertAlmostEqual(val_625, 5.0, places=4)
        sav = compute_annual_savings(1000.0, 800.0, avg_multiplying_factor=100.0, days_evaluated=365, cost_per_kwh_inr=0.25)
        self.assertAlmostEqual(sav, 5000.0, places=2)

    def test_hierarchy_reconciliation_exactness(self):
        master = pd.DataFrame(
            {
                "METER_CODE": ["M1", "M2", "M3"],
                "substation": ["S1", "S1", "S2"],
                "division": ["D1", "D1", "D1"],
                "circle": ["C1", "C1", "C1"],
            }
        )
        preds = pd.DataFrame(
            {
                "METER_CODE": ["M1", "M2", "M3"],
                "INTERVAL_END_TIME": pd.to_datetime(["2026-10-01 00:15:00"] * 3),
                "pred_kwh_import": [1.5, 2.5, 3.0],
            }
        )
        hier = aggregate_hierarchy(preds, master)
        self.assertAlmostEqual(float(hier["substation"]["pred_kwh_import"].sum()), 7.0)
        self.assertAlmostEqual(float(hier["division"]["pred_kwh_import"].sum()), 7.0)
        self.assertAlmostEqual(float(hier["circle"]["pred_kwh_import"].sum()), 7.0)

    def test_api_dashboard_and_submission(self):
        py_compile.compile("app/dashboard.py", doraise=True)
        p = get_peaks(feeder=None)
        fl = get_flags(feeder=None, limit=5)
        hi = get_hierarchy(level="circle", limit=5)
        self.assertGreater(len(p["peaks"]), 0)
        self.assertEqual(len(fl["flags"]), 5)
        self.assertEqual(len(hi["rows"]), 5)
        f0, d0 = p["peaks"][0]["METER_CODE"], p["peaks"][0]["date"]
        fc = get_forecast(feeder=f0, date=d0, cu=6.0, co=4.0)
        self.assertEqual(len(fc["rows"]), 96)
        self.assertAlmostEqual(fc["tau"], 0.6)

        sub_path = os.path.abspath(os.path.join("..", "outputs", "TESTBENCHERS_S1_predictions.parquet"))
        self.assertTrue(os.path.exists(sub_path))
        sub = pd.read_parquet(sub_path)
        self.assertEqual(len(sub), 3771493)
        self.assertEqual(list(sub.columns), ["METER_CODE", "INTERVAL_END_TIME", "pred_kwh_import"])


if __name__ == "__main__":
    unittest.main()
