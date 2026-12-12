from pathlib import Path

import pytest
from fastapi.testclient import TestClient


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_version"] == "test"


def test_predict_returns_valid_alert(client, example):
    r = client.post("/predict", json=example)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["alert_level"] <= 3
    assert body["pm25_estimate"] > 0
    assert body["model_version"] == "test"
    assert body["alert_label"].startswith(str(body["alert_level"]))


def test_predict_rejects_dew_point_above_temperature(client, example):
    example["weather"]["dewp"] = example["weather"]["temp"] + 5
    assert client.post("/predict", json=example).status_code == 422


def test_predict_rejects_missing_sensors_and_bad_values(client, example):
    no_sensors = {**example, "sensors": []}
    assert client.post("/predict", json=no_sensors).status_code == 422
    example["sensors"][0]["pm25"] = -3
    assert client.post("/predict", json=example).status_code == 422
    example["sensors"][0]["pm25"] = 50
    example["weather"]["wd"] = "XYZ"
    assert client.post("/predict", json=example).status_code == 422


def test_low_coverage_flag_and_precautionary_threshold(client, example):
    # Huairou with only far-away sensors -> low coverage, warning, lowered threshold
    example["sensors"] = [{"station_id": "Tiantan", "lat": 39.886, "lon": 116.407, "pm25": 140.0}]
    body = client.post("/predict", json=example).json()
    assert body["low_coverage"] is True
    assert body["warning"] and "1.4x" in body["warning"]
    assert body["threshold_scale_used"] == pytest.approx(0.8)
    # same reading from a sensor 1 km away -> dense, standard threshold
    example["sensors"] = [{"station_id": "near", "lat": 40.33, "lon": 116.63, "pm25": 140.0}]
    body = client.post("/predict", json=example).json()
    assert body["low_coverage"] is False
    assert body["threshold_scale_used"] == 1.0


def test_health_503_when_model_missing(monkeypatch, tmp_path):
    from green_pulse import api

    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("MODEL_VERSION", "does-not-exist")
    api.load.cache_clear()
    assert TestClient(api.app).get("/health").status_code == 503


@pytest.mark.skipif(not (Path(__file__).parents[1] / "models" / "v2" / "model.joblib").exists(),
                    reason="committed model not present")
def test_committed_model_serves(monkeypatch, example):
    """The artifact that the Docker image ships must load with the pinned scikit-learn."""
    from green_pulse import api

    monkeypatch.setenv("MODEL_DIR", str(Path(__file__).parents[1] / "models"))
    monkeypatch.setenv("MODEL_VERSION", "v2")
    api.load.cache_clear()
    body = TestClient(api.app).post("/predict", json=example).json()
    assert body["model_version"] == "v2"
    assert 100 < body["pm25_estimate"] < 600  # neighbours read 280-310 on a stagnant winter day
    api.load.cache_clear()
