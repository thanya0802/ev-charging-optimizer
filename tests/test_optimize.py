import numpy as np

from evopt import config
from evopt.data import clean_sessions
from evopt.optimize import charge_on_arrival, optimize_day, run_day, slot_capacities
from tests.fixtures import make_sessions


def _one_day():
    s = clean_sessions(make_sessions(days=1, per_day=15))
    return s, s["start"].min().normalize()


def test_every_session_gets_its_energy_and_limits_hold():
    day, d0 = _one_day()
    cap, n = slot_capacities(day, d0)
    energy = day["energy_kwh"].to_numpy()
    prices = np.array([config.tou_price(h % 24) for h in range(n)])
    for w in [0.0, 1.0]:
        x = optimize_day(cap, energy, prices, w)
        assert np.allclose(x.sum(axis=1), energy, atol=1e-6)
        assert (x <= cap + 1e-6).all() and (x >= -1e-9).all()


def test_baseline_delivers_energy_on_arrival():
    day, d0 = _one_day()
    cap, _ = slot_capacities(day, d0)
    energy = day["energy_kwh"].to_numpy()
    x = charge_on_arrival(cap, energy)
    assert np.allclose(x.sum(axis=1), energy, atol=1e-6)


def test_optimized_cost_never_exceeds_baseline():
    day, _ = _one_day()
    r = run_day(day, peak_weight=0.0)
    assert r.cost_optimized <= r.cost_baseline + 1e-6


def test_peak_weight_lowers_or_keeps_peak():
    day, _ = _one_day()
    cost_only = run_day(day, peak_weight=0.0)
    flat = run_day(day, peak_weight=5.0)
    assert flat.peak_optimized_kw <= cost_only.peak_optimized_kw + 1e-6
