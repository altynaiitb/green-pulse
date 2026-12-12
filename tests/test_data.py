import numpy as np
import pandas as pd

from green_pulse.data import clean_hourly, daily_station


def _hourly(values):
    t = pd.date_range("2016-01-01", periods=len(values), freq="h")
    df = pd.DataFrame({"time": t, "year": t.year, "month": t.month, "day": t.day, "hour": t.hour,
                       "station": "Dongsi", "PM2.5": values, "wd": "N"})
    for c in ["PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]:
        df[c] = 1.0
    return df


def test_clean_fills_short_gaps_only():
    v = [10.0, np.nan, np.nan, 40.0] + [50.0] + [np.nan] * 5 + [100.0]
    out = clean_hourly(_hourly(v))["PM2.5"].to_numpy()
    np.testing.assert_allclose(out[:4], [10, 20, 30, 40])
    assert np.isnan(out[5:10]).sum() == 2  # a 5-hour gap is only partly filled (limit=3) ...
    assert np.isnan(out[8:10]).all()       # ... the rest stays missing


def test_daily_requires_min_hours():
    v = [100.0] * 14 + [np.nan] * 10 + [50.0] * 24  # 14 valid + 3 interpolated = 17 hours
    d = daily_station(clean_hourly(_hourly(v)))
    assert np.isnan(d["PM2.5"].iloc[0])  # 17 < 18 required hours
    assert d["PM2.5"].iloc[1] == 50
