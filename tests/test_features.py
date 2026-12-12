import numpy as np
import pandas as pd
import pytest

from green_pulse.config import STATIONS
from green_pulse.data import is_heating
from green_pulse.features import FEATURES, alert_level, build_rows, features_from_request, spatial_block


def test_alert_level_boundaries():
    assert list(alert_level([0, 75, 75.01, 150, 150.01, 250, 250.01, 999])) == [0, 0, 1, 1, 2, 2, 3, 3]


def test_spatial_block_idw_nearest_and_missing():
    pm = np.log1p(np.array([[100.0, 10.0, 999.0]]))
    dist = np.array([[2.0, 4.0, 1.0]])
    avail = np.array([[True, True, False]])  # the closest sensor is offline
    out = spatial_block(pm, dist, avail)
    w = np.array([1 / 4, 1 / 16])
    assert out["idw_log_pm25"][0] == pytest.approx((w * pm[0, :2]).sum() / w.sum())
    assert out["nn_dist_km"][0] == pytest.approx(2.0)
    assert out["nn_log_pm25"][0] == pytest.approx(np.log1p(100))
    assert out["n_sensors"][0] == 2
    empty = spatial_block(pm, dist, np.zeros_like(avail))
    assert np.isnan(empty["idw_log_pm25"][0]) and empty["n_sensors"][0] == 0


def test_training_and_serving_features_are_identical():
    """Guards against training/serving skew: the API must rebuild exactly the training row."""
    date = pd.Timestamp("2016-12-20")
    names = ["Huairou", "Shunyi", "Dingling"]
    daily = pd.DataFrame({
        "station": names, "date": date, "PM2.5": [300.0, 310.0, 280.0], "TEMP": [-3.1, -2.0, -4.0],
        "PRES": [1021.0] * 3, "DEWP": [-6.0] * 3, "RAIN": [0.0] * 3, "WSPM": [0.9] * 3,
        "u": [0.3] * 3, "v": [0.4] * 3, "heating": [True] * 3,
    })
    row = build_rows(daily, targets=["Huairou"]).iloc[0]
    sensors = [{"station_id": n, "lat": STATIONS[n][0], "lon": STATIONS[n][1], "pm25": p}
               for n, p in [("Shunyi", 310.0), ("Dingling", 280.0)]]
    weather = {"date": date, "temp": -3.1, "pres": 1021.0, "dewp": -6.0, "rain": 0.0, "wspm": 0.9, "u": 0.3, "v": 0.4}
    api_row = features_from_request(weather, STATIONS["Huairou"], sensors).iloc[0]
    np.testing.assert_allclose(api_row[FEATURES].to_numpy(float), row[FEATURES].to_numpy(float), rtol=1e-9)


def test_heating_season():
    d = pd.to_datetime(["2016-11-14", "2016-11-15", "2017-01-10", "2017-03-15", "2017-03-16", "2016-07-01"])
    assert list(is_heating(d)) == [False, True, True, True, False, False]
