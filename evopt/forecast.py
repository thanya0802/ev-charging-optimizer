"""Daily charging-demand forecasting with a rolling-origin backtest.

Target: total energy (kWh) of sessions starting each day, across all stations.
Models: seasonal naive (same weekday last week) vs gradient boosting on lag and calendar features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config

LAGS = [1, 7, 14]


def daily_demand(sessions: pd.DataFrame) -> pd.Series:
    s = sessions.set_index("start")["energy_kwh"].resample("D").sum()
    return s.asfreq("D", fill_value=0.0)


def make_features(y: pd.Series) -> pd.DataFrame:
    X = pd.DataFrame(index=y.index)
    for lag in LAGS:
        X[f"lag_{lag}"] = y.shift(lag)
    X["roll_mean_7"] = y.shift(1).rolling(7).mean()
    X["dow"] = y.index.day_of_week
    X["month"] = y.index.month
    return X


def _recursive_forecast(model, history: pd.Series, horizon: int) -> np.ndarray:
    """Predict day by day, feeding each prediction back in as a lag, so no future data is used."""
    hist = history.copy()
    preds = []
    for _ in range(horizon):
        nxt = hist.index[-1] + pd.Timedelta(days=1)
        ext = pd.concat([hist, pd.Series([np.nan], index=[nxt])])
        x = make_features(ext).iloc[[-1]]
        p = max(float(model.predict(x)[0]), 0.0)
        preds.append(p)
        hist = pd.concat([hist, pd.Series([p], index=[nxt])])
    return np.array(preds)


def backtest(y: pd.Series, folds: int = config.BACKTEST_FOLDS,
             horizon: int = config.FORECAST_HORIZON_DAYS) -> pd.DataFrame:
    """Rolling-origin backtest: train on everything before each origin, forecast the next `horizon` days."""
    rows = []
    for k in range(folds, 0, -1):
        origin = len(y) - k * horizon
        train, test = y.iloc[:origin], y.iloc[origin:origin + horizon]
        if len(train) < 60:
            continue
        X = make_features(train).dropna()
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
        model.fit(X, train.loc[X.index])
        gb = _recursive_forecast(model, train, len(test))
        naive = y.shift(7).iloc[origin:origin + horizon].to_numpy()  # same weekday last week
        for d, actual, p_gb, p_nv in zip(test.index, test.to_numpy(), gb, naive):
            rows.append({"date": d, "actual": actual, "gbm": p_gb,
                         "seasonal_naive": p_nv, "fold": folds - k})
    return pd.DataFrame(rows)


def score(bt: pd.DataFrame) -> dict:
    """MAE and WAPE (total absolute error / total actual) for each model."""
    out = {}
    for m in ["seasonal_naive", "gbm"]:
        err = (bt[m] - bt["actual"]).abs()
        out[m] = {"mae_kwh": round(float(err.mean()), 2),
                  "wape_pct": round(float(100 * err.sum() / bt["actual"].sum()), 2)}
    return out
