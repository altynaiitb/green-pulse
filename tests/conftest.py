import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from green_pulse.features import FEATURES
from green_pulse.modeling import make_model

EXAMPLE = {
    "date": "2016-12-20",
    "location": {"lat": 40.328, "lon": 116.628},
    "weather": {"temp": -3.1, "pres": 1021.0, "dewp": -6.0, "rain": 0, "wspm": 0.9, "wd": "SW"},
    "sensors": [
        {"station_id": "Shunyi", "lat": 40.127, "lon": 116.655, "pm25": 310.0},
        {"station_id": "Dingling", "lat": 40.292, "lon": 116.220, "pm25": 280.0},
    ],
}


@pytest.fixture()
def tiny_model_dir(tmp_path, monkeypatch):
    """A small model trained on synthetic rows, so API tests never depend on the dataset.
    The target follows the neighbours' IDW reading, like the real model."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, len(FEATURES))), columns=FEATURES)
    X["idw_log_pm25"] = rng.uniform(2, 6.5, 400)
    y = X["idw_log_pm25"] + rng.normal(0, 0.05, 400)
    model = make_model(0).set_params(max_iter=50).fit(X, y)
    d = tmp_path / "test"
    d.mkdir()
    joblib.dump(model, d / "model.joblib")
    meta = {"version": "test", "features": FEATURES, "low_coverage_km": 15.0,
            "low_coverage_threshold_scale": 0.8, "low_coverage_mae_ratio": 1.4}
    (d / "metadata.json").write_text(json.dumps(meta))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("MODEL_VERSION", "test")
    from green_pulse import api

    api.load.cache_clear()
    yield tmp_path
    api.load.cache_clear()


@pytest.fixture()
def client(tiny_model_dir):
    from green_pulse.api import app

    return TestClient(app)


@pytest.fixture()
def example():
    return json.loads(json.dumps(EXAMPLE))
