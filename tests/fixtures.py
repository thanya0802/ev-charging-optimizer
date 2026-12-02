"""Small synthetic sessions for tests only (never used for reported results)."""
import numpy as np
import pandas as pd


def make_sessions(days: int = 120, per_day: int = 12, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    base = pd.Timestamp("2020-01-01")
    for d in range(days):
        for _ in range(per_day):
            start = base + pd.Timedelta(days=d, hours=float(rng.uniform(7, 20)))
            dwell = float(rng.uniform(1, 10))
            energy = float(min(rng.uniform(2, 25), 6.6 * dwell * 0.9))
            rows.append({"start": start, "end": start + pd.Timedelta(hours=dwell),
                         "energy_kwh": energy, "station": f"S{rng.integers(1, 5)}"})
    return pd.DataFrame(rows)
