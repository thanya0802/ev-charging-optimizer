# EV Charging Cost Optimizer

Forecasts daily EV charging demand and schedules charging to cut electricity cost under time-of-use rates,
then replays real historical sessions to measure the savings and the effect on the site's peak load.

**Data:** City of Palo Alto EV charging station usage (public extract). **Methods:** gradient-boosting forecasting with a
rolling backtest, linear programming (SciPy HiGHS), and historical replay simulation.

## Results

On **9,697 real charging sessions** from a public City of Palo Alto extract (July 2011 – March 2013, 9,999 rows before
cleaning). The optimization replays the most recent **365 days (7,420 sessions, 50,461 kWh)**.

**Forecasting daily demand** (rolling-origin backtest, 12 folds × 7 days)

| Model | MAE (kWh/day) | WAPE |
|---|---|---|
| Seasonal naive (same weekday last week) | 43.7 | 25.0% |
| Gradient boosting (lags + calendar features) | **34.5** | **19.7%** |

Gradient boosting cut forecast error by about 21% versus the seasonal baseline.

**Optimizing charging** (vs charge-on-arrival: cost $16,361, average daily peak 19.2 kW)

| Peak weight ($/kW) | Energy cost saved | Average daily peak | Peak change |
|---|---|---|---|
| 0 (cost only) | 6.2% | 21.7 kW | **+13.1%** |
| 0.25 | 5.8% | 11.3 kW | **−41.1%** |
| 0.5 | 5.4% | 10.8 kW | −43.9% |
| 1.0 | 4.5% | 10.1 kW | −47.5% |
| 2.0 | 2.8% | 9.6 kW | −50.2% |

**Key finding:** optimizing for cost alone moves charging into the cheapest hours together and *raises* the site's
peak by 13% (a "rebound peak"). Adding a small peak penalty keeps almost all of the savings (5.8% vs 6.2%) while
cutting the average daily peak by 41%. Savings are modest because many sessions are short or arrive in off-peak
hours, leaving limited flexibility.

![Average daily charging load](results/load_profile.png)
![Cost vs peak trade-off](results/tradeoff.png)
![Demand forecast backtest](results/forecast_backtest.png)

## How it works

1. **Clean sessions** (`evopt/data.py`): keep sessions with at least 0.5 kWh and a plug-in time between 0 and 24 hours.
2. **Forecast demand** (`evopt/forecast.py`): daily energy demand; gradient boosting on lags (1, 7, 14 days),
   a 7-day rolling mean, weekday and month, versus a seasonal-naive baseline (same weekday last week).
   Rolling-origin backtest: 12 folds of 7 days, trained only on data before each fold. Metrics: MAE and WAPE.
3. **Optimize charging** (`evopt/optimize.py`): for each day, a linear program chooses how much energy each car
   receives in each hour.
   - Objective: minimize `sum(price × energy) + peak_weight × site_peak`
   - Every car receives exactly the energy it actually received in the data
   - Charging only while plugged in, at no more than the charger's power
4. **Simulate** (`evopt/simulate.py`): replay the most recent 365 days and compare with the baseline,
   where every car charges at full power from the moment it plugs in.

## Assumptions and limitations

- **Time-of-use rate:** a typical US structure (peak 4–9 pm $0.45/kWh, off-peak $0.28, midnight–6 am $0.18),
  set in `evopt/config.py`. Replace it with a real published tariff to model a specific utility.
- **Charger power:** 6.6 kW (common Level 2), raised for any session that really delivered more.
- **Perfect knowledge of departure times and energy needs:** a real system must predict these,
  so the savings here are an upper bound.
- **Daily site peak only;** no demand-charge tariff, battery degradation or grid constraints.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Save the Palo Alto CSV as data/sessions.csv
make test
make run
```
