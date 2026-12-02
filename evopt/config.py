"""All settings in one place. Values marked ASSUMPTION are modelling choices, documented in the README."""

# Charger power for a Level 2 port, in kW. ASSUMPTION: 6.6 kW is a common Level 2 rating.
CHARGER_KW = 6.6

# Session filters
MIN_ENERGY_KWH = 0.5          # ignore near-empty sessions
MAX_DWELL_HOURS = 24.0        # ignore sessions plugged in longer than a day


def tou_price(hour: int) -> float:
    """Time-of-use electricity price by hour of day, in $/kWh.

    ASSUMPTION: a typical US time-of-use structure (expensive 4-9 pm, cheap overnight).
    Replace with a real published tariff to model a specific utility.
    """
    if 16 <= hour < 21:
        return 0.45   # peak
    if 0 <= hour < 6:
        return 0.18   # super off-peak
    return 0.28       # off-peak


# Simulation window: number of most recent days to optimize
SIM_DAYS = 365

# Peak-penalty weights ($ per kW of daily site peak) for the cost vs peak trade-off curve
PEAK_WEIGHTS = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0]

# Forecasting: rolling backtest settings
FORECAST_HORIZON_DAYS = 7
BACKTEST_FOLDS = 12
