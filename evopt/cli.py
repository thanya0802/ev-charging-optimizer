"""Run the whole study:  python -m evopt.cli --data data/sessions.csv"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config  # noqa: E402
from .data import load_sessions  # noqa: E402
from .forecast import backtest, daily_demand, score  # noqa: E402
from .simulate import simulate, summarize  # noqa: E402


def avg_profile(results, attr: str) -> np.ndarray:
    prof = np.zeros(24)
    for r in results:
        load = getattr(r, attr)
        for t, v in enumerate(load):
            prof[t % 24] += v
    return prof / len(results)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--days", type=int, default=config.SIM_DAYS)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    sessions = load_sessions(a.data)
    print(f"Sessions: {sessions.attrs['rows_in']} rows in, {sessions.attrs['rows_kept']} kept "
          f"({sessions['start'].min():%Y-%m-%d} to {sessions['start'].max():%Y-%m-%d})")

    # 1. Forecasting
    y = daily_demand(sessions)
    bt = backtest(y)
    bt.to_csv(out / "forecast_backtest.csv", index=False)
    fc = score(bt)
    print("Forecast backtest:", fc)

    # 2. Optimization + simulation across peak weights
    rows, runs = [], {}
    for w in config.PEAK_WEIGHTS:
        res = simulate(sessions, a.days, w)
        runs[w] = res
        rows.append(summarize(res, w))
        print(rows[-1])

    summary = {"cleaning": {"rows_in": sessions.attrs["rows_in"], "rows_kept": sessions.attrs["rows_kept"]},
               "forecast": fc, "optimization": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # 3. Charts
    hours = np.arange(24)
    peak_hours = [h for h in hours if config.tou_price(h) >= 0.45]
    w_flat = config.PEAK_WEIGHTS[3]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axvspan(min(peak_hours) - 0.5, max(peak_hours) + 0.5, color="red", alpha=0.08, label="Peak price hours")
    ax.plot(hours, avg_profile(runs[0.0], "load_baseline"), label="Charge on arrival")
    ax.plot(hours, avg_profile(runs[0.0], "load_optimized"), label="Optimized: cost only")
    ax.plot(hours, avg_profile(runs[w_flat], "load_optimized"), label=f"Optimized: cost + peak (weight {w_flat})")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Average site load (kW)")
    ax.set_title("Average daily charging load")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "load_profile.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["avg_daily_peak_optimized_kw"] for r in rows], [r["cost_saved_pct"] for r in rows], marker="o")
    for r in rows:
        ax.annotate(f"w={r['peak_weight']}", (r["avg_daily_peak_optimized_kw"], r["cost_saved_pct"]), fontsize=8)
    ax.axvline(rows[0]["avg_daily_peak_baseline_kw"], color="grey", ls="--", label="Charge-on-arrival peak")
    ax.set_xlabel("Average daily peak (kW)")
    ax.set_ylabel("Energy cost saved (%)")
    ax.set_title("Cost vs peak trade-off")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "tradeoff.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(bt["date"], bt["actual"], label="Actual", color="black")
    ax.plot(bt["date"], bt["seasonal_naive"], label="Seasonal naive", alpha=0.7)
    ax.plot(bt["date"], bt["gbm"], label="Gradient boosting", alpha=0.9)
    ax.set_ylabel("Daily energy (kWh)")
    ax.set_title("Demand forecast backtest")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "forecast_backtest.png", dpi=150)
    print(f"Wrote results to {out}/")


if __name__ == "__main__":
    main()
