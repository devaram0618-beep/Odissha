"""FastAPI backend serving forecasts, daily peaks, anomaly flags, and hierarchy totals."""

from __future__ import annotations

import os
from typing import Optional
import pandas as pd
from fastapi import FastAPI, Query

from src.cost import interpolate_quantile, newsvendor_tau

app = FastAPI(title="FeederCast API", version="1.0")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "outputs"))


def _load_demo() -> pd.DataFrame:
    return pd.read_parquet(os.path.join(OUT_DIR, "dashboard_oct_sample.parquet"))


@app.get("/forecast")
def get_forecast(
    feeder: str = Query(...),
    date: Optional[str] = Query(None),
    cu: float = Query(6.0),
    co: float = Query(4.0),
):
    df = _load_demo()
    sub = df[df["METER_CODE"] == feeder].copy()
    if date:
        sub = sub[pd.to_datetime(sub["date"]).dt.strftime("%Y-%m-%d") == date]
    if sub.empty:
        return {"feeder": feeder, "rows": []}

    tau = newsvendor_tau(cu, co)
    q_dict = {q: sub[f"q{int(q * 100)}"].values for q in (0.10, 0.25, 0.50, 0.75, 0.90)}
    sub["planned_kwh"] = interpolate_quantile(q_dict, tau)
    sub["tau"] = round(tau, 3)
    sub["INTERVAL_END_TIME"] = sub["INTERVAL_END_TIME"].astype(str)
    sub["date"] = pd.to_datetime(sub["date"]).dt.strftime("%Y-%m-%d")
    return {"feeder": feeder, "tau": round(tau, 3), "rows": sub.to_dict(orient="records")}


@app.get("/peaks")
def get_peaks(feeder: Optional[str] = Query(None)):
    df = _load_demo()
    if feeder:
        df = df[df["METER_CODE"] == feeder]
    idx = df.groupby(["METER_CODE", "date"])["pred_kwh_import"].idxmax()
    peaks = df.loc[idx, ["METER_CODE", "date", "slot", "pred_kwh_import", "cqr_lo", "cqr_hi"]].copy()
    peaks["date"] = pd.to_datetime(peaks["date"]).dt.strftime("%Y-%m-%d")
    return {"peaks": peaks.head(200).to_dict(orient="records")}


@app.get("/flags")
def get_flags(feeder: Optional[str] = Query(None), limit: int = Query(200)):
    flags = pd.read_parquet(os.path.join(OUT_DIR, "abnormal_flags.parquet"))
    if feeder:
        flags = flags[flags["METER_CODE"] == feeder]
    flags = flags.sort_values("date", ascending=False).head(limit).copy()
    flags["date"] = pd.to_datetime(flags["date"]).dt.strftime("%Y-%m-%d")
    return {"flags": flags.to_dict(orient="records")}


@app.get("/hierarchy")
def get_hierarchy(level: str = Query("circle"), limit: int = Query(500)):
    path = os.path.join(OUT_DIR, f"oct2026_{level}_totals.parquet")
    if not os.path.exists(path):
        return {"error": f"Unknown level {level}"}
    hdf = pd.read_parquet(path).head(limit).copy()
    hdf["INTERVAL_END_TIME"] = hdf["INTERVAL_END_TIME"].astype(str)
    return {"level": level, "rows": hdf.to_dict(orient="records")}
