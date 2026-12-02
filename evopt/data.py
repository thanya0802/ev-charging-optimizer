"""Load and clean EV charging sessions.

Expected input: the City of Palo Alto EV charging station usage CSV. Only four columns are needed;
COLUMN_MAP lists the names this loader accepts for each.
"""
from __future__ import annotations

import pandas as pd

from . import config

COLUMN_MAP = {
    "start": ["Start Date", "start_date", "start", "connectionTime"],
    "end": ["End Date", "end_date", "end", "disconnectTime"],
    "energy_kwh": ["Energy (kWh)", "energy_kwh", "kWhDelivered", "Energy"],
    "station": ["Station Name", "station", "stationID", "Station"],
}


def _pick(df: pd.DataFrame, names: list[str]) -> str:
    for n in names:
        if n in df.columns:
            return n
    raise KeyError(f"None of {names} found. Columns in file: {list(df.columns)}")


def load_sessions(path: str) -> pd.DataFrame:
    """Return one row per charging session: start, end, dwell_h, energy_kwh, station."""
    raw = pd.read_csv(path, low_memory=False)
    df = pd.DataFrame({key: raw[_pick(raw, names)] for key, names in COLUMN_MAP.items()})
    df["start"] = pd.to_datetime(df["start"], errors="coerce", format="mixed")
    df["end"] = pd.to_datetime(df["end"], errors="coerce", format="mixed")
    df["energy_kwh"] = pd.to_numeric(df["energy_kwh"], errors="coerce")
    return clean_sessions(df)


def clean_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Drop unusable rows and record how many were kept, so the cleaning is transparent."""
    n0 = len(df)
    df = df.dropna(subset=["start", "end", "energy_kwh"]).copy()
    df["dwell_h"] = (df["end"] - df["start"]).dt.total_seconds() / 3600
    df = df[(df["energy_kwh"] >= config.MIN_ENERGY_KWH)
            & (df["dwell_h"] > 0) & (df["dwell_h"] <= config.MAX_DWELL_HOURS)]
    df = df.sort_values("start").reset_index(drop=True)
    df.attrs["rows_in"] = n0
    df.attrs["rows_kept"] = len(df)
    return df
