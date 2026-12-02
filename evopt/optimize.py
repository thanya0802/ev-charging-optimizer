"""Smart-charging optimization for one day of sessions, as a linear program.

Decision variables: x[s, t] = energy (kWh) delivered to session s in hour slot t, plus p = the site's peak hourly load.
Objective:  minimize  sum(price[t] * x[s, t])  +  peak_weight * p
Constraints:
  - each session receives exactly the energy it actually received:   sum_t x[s, t] = E[s]
  - power limit while plugged in:          0 <= x[s, t] <= P[s] * (hours plugged in during slot t)
  - p is at least the site load in every slot:   sum_s x[s, t] <= p
With peak_weight = 0 this is pure cost minimization; larger weights trade cost for a flatter load.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from . import config


@dataclass
class DayResult:
    date: pd.Timestamp
    sessions: int
    energy_kwh: float
    cost_baseline: float
    cost_optimized: float
    peak_baseline_kw: float
    peak_optimized_kw: float
    load_baseline: np.ndarray      # kWh per hour slot (= average kW)
    load_optimized: np.ndarray


def slot_capacities(day: pd.DataFrame, day_start: pd.Timestamp) -> tuple[np.ndarray, int]:
    """Return a (sessions x slots) matrix of the max kWh each session can take in each hour slot."""
    starts = ((day["start"] - day_start).dt.total_seconds() / 3600).to_numpy()
    ends = ((day["end"] - day_start).dt.total_seconds() / 3600).to_numpy()
    n_slots = int(np.ceil(ends.max()))
    # Power per session: the charger rating, or higher if the session really delivered more (keeps it feasible)
    power = np.maximum(config.CHARGER_KW, day["energy_kwh"].to_numpy() / (ends - starts) * 1.001)
    t0 = np.arange(n_slots)
    overlap = np.clip(np.minimum(ends[:, None], t0 + 1) - np.maximum(starts[:, None], t0), 0, None)
    return overlap * power[:, None], n_slots


def charge_on_arrival(cap: np.ndarray, energy: np.ndarray) -> np.ndarray:
    """Baseline: every car charges at full power from plug-in until it has its energy."""
    x = np.zeros_like(cap)
    remaining = energy.copy()
    for t in range(cap.shape[1]):
        take = np.minimum(cap[:, t], remaining)
        x[:, t] = take
        remaining -= take
    return x


def optimize_day(cap: np.ndarray, energy: np.ndarray, prices: np.ndarray, peak_weight: float) -> np.ndarray:
    """Solve the LP; returns x as a (sessions x slots) matrix."""
    s_idx, t_idx = np.nonzero(cap > 1e-9)
    n_x = len(s_idx)
    c = np.concatenate([prices[t_idx], [peak_weight]])
    # Equality: each session gets its energy
    A_eq = coo_matrix((np.ones(n_x), (s_idx, np.arange(n_x))), shape=(cap.shape[0], n_x + 1))
    # Inequality: site load in each slot minus p <= 0
    rows = np.concatenate([t_idx, np.arange(cap.shape[1])])
    cols = np.concatenate([np.arange(n_x), np.full(cap.shape[1], n_x)])
    vals = np.concatenate([np.ones(n_x), -np.ones(cap.shape[1])])
    A_ub = coo_matrix((vals, (rows, cols)), shape=(cap.shape[1], n_x + 1))
    bounds = [(0, u) for u in cap[s_idx, t_idx]] + [(0, None)]
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(cap.shape[1]), A_eq=A_eq, b_eq=energy,
                  bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    x = np.zeros_like(cap)
    x[s_idx, t_idx] = res.x[:n_x]
    return x


def run_day(day: pd.DataFrame, peak_weight: float) -> DayResult:
    day_start = day["start"].min().normalize()
    cap, n_slots = slot_capacities(day, day_start)
    energy = day["energy_kwh"].to_numpy()
    prices = np.array([config.tou_price(h % 24) for h in range(n_slots)])
    base = charge_on_arrival(cap, energy)
    opt = optimize_day(cap, energy, prices, peak_weight)
    lb, lo = base.sum(axis=0), opt.sum(axis=0)
    return DayResult(day_start, len(day), float(energy.sum()),
                     float(prices @ lb), float(prices @ lo), float(lb.max()), float(lo.max()), lb, lo)
