import pandas as pd

from evopt.data import load_sessions
from evopt.forecast import backtest, daily_demand, make_features, score
from tests.fixtures import make_sessions


def test_loader_reads_palo_alto_columns(tmp_path):
    csv = tmp_path / "s.csv"
    pd.DataFrame({
        "Station Name": ["A", "B", "C"],
        "Start Date": ["7/29/2011 20:17", "7/30/2011 0:00", "7/30/2011 8:16"],
        "End Date": ["7/29/2011 23:20", "7/30/2011 0:02", "7/30/2011 12:34"],
        "Energy (kWh)": [6.25, 0.1, 15.9],
    }).to_csv(csv, index=False)
    s = load_sessions(str(csv))
    assert len(s) == 2                      # the 0.1 kWh session is dropped
    assert s.attrs["rows_in"] == 3
    assert (s["dwell_h"] > 0).all()


def test_features_use_only_past_values():
    y = daily_demand(make_sessions(days=40))
    X = make_features(y)
    assert X["lag_1"].iloc[10] == y.iloc[9]
    assert abs(X["roll_mean_7"].iloc[10] - y.iloc[3:10].mean()) < 1e-9


def test_backtest_runs_and_scores():
    y = daily_demand(make_sessions(days=150))
    bt = backtest(y, folds=3, horizon=7)
    assert len(bt) == 21
    sc = score(bt)
    assert set(sc) == {"seasonal_naive", "gbm"}
