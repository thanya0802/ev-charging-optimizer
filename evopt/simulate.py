"""Replay real sessions day by day: charge-on-arrival vs optimized charging."""
from __future__ import annotations

import pandas as pd

from .optimize import DayResult, run_day


def simulate(sessions: pd.DataFrame, days: int, peak_weight: float) -> list[DayResult]:
    last = sessions["start"].max().normalize()
    window = sessions[sessions["start"] >= last - pd.Timedelta(days=days - 1)]
    return [run_day(g, peak_weight) for _, g in window.groupby(window["start"].dt.normalize())]


def summarize(results: list[DayResult], peak_weight: float) -> dict:
    cb = sum(r.cost_baseline for r in results)
    co = sum(r.cost_optimized for r in results)
    pb = sum(r.peak_baseline_kw for r in results) / len(results)
    po = sum(r.peak_optimized_kw for r in results) / len(results)
    return {
        "peak_weight": peak_weight,
        "days": len(results),
        "sessions": sum(r.sessions for r in results),
        "energy_kwh": round(sum(r.energy_kwh for r in results), 1),
        "cost_baseline_usd": round(cb, 2),
        "cost_optimized_usd": round(co, 2),
        "cost_saved_pct": round(100 * (cb - co) / cb, 2),
        "avg_daily_peak_baseline_kw": round(pb, 2),
        "avg_daily_peak_optimized_kw": round(po, 2),
        "peak_change_pct": round(100 * (po - pb) / pb, 2),
    }
