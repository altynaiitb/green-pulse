"""Alert-level API.

    uvicorn green_pulse.api:app --host 0.0.0.0 --port 8000

GET  /health   liveness + which model version is loaded
POST /predict  estimate daily PM2.5 and the alert level at a location from local weather
               and the readings of whatever sensors are available

The model version is chosen with the MODEL_VERSION environment variable (default v2);
rolling back is `MODEL_VERSION=v1` plus a restart (see README, "Rollback plan").
"""

from __future__ import annotations

import datetime as dt
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from . import __version__
from .config import ALERT_LABELS, MODELS_DIR, SPARSE_KM
from .data import WIND_DIR_DEG
from .features import alert_level, features_from_request

CompassDir = Literal["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                     "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


class Weather(BaseModel):
    """Daily means at the target location (daily total for rain)."""
    temp: float = Field(..., ge=-40, le=50, description="air temperature, degC")
    pres: float = Field(..., ge=900, le=1100, description="pressure, hPa")
    dewp: float = Field(..., ge=-50, le=40, description="dew point, degC")
    rain: float = Field(0.0, ge=0, le=500, description="precipitation, mm/day")
    wspm: float = Field(..., ge=0, le=40, description="wind speed, m/s")
    wd: CompassDir = Field(..., description="prevailing wind direction (blowing from)")

    @model_validator(mode="after")
    def dew_point_not_above_temperature(self):
        if self.dewp > self.temp + 0.5:
            raise ValueError("dew point cannot exceed air temperature")
        return self


class Sensor(BaseModel):
    station_id: str = Field(..., min_length=1, max_length=64)
    lat: float = Field(..., ge=39.4, le=41.1, description="Beijing municipality only")
    lon: float = Field(..., ge=115.4, le=117.6)
    pm25: float = Field(..., ge=0, le=1500, description="daily mean PM2.5, ug/m3")


class Location(BaseModel):
    lat: float = Field(..., ge=39.4, le=41.1)
    lon: float = Field(..., ge=115.4, le=117.6)


class PredictRequest(BaseModel):
    date: dt.date
    location: Location
    weather: Weather
    sensors: list[Sensor] = Field(..., min_length=1, max_length=50)

    model_config = {"json_schema_extra": {"example": {
        "date": "2016-12-20",
        "location": {"lat": 40.328, "lon": 116.628},
        "weather": {"temp": -3.1, "pres": 1021.0, "dewp": -6.0, "rain": 0, "wspm": 0.9, "wd": "SW"},
        "sensors": [
            {"station_id": "Shunyi", "lat": 40.127, "lon": 116.655, "pm25": 310.0},
            {"station_id": "Dingling", "lat": 40.292, "lon": 116.220, "pm25": 280.0},
        ],
    }}}


class PredictResponse(BaseModel):
    pm25_estimate: float
    alert_level: int
    alert_label: str
    low_coverage: bool
    nearest_sensor_km: float
    mean_dist_3_nearest_km: float
    threshold_scale_used: float
    model_version: str
    warning: str | None = None


def model_dir() -> Path:
    return Path(os.environ.get("MODEL_DIR", MODELS_DIR)) / os.environ.get("MODEL_VERSION", "v2")


@lru_cache(maxsize=4)
def load(path: str):
    p = Path(path)
    meta = json.loads((p / "metadata.json").read_text())
    return joblib.load(p / "model.joblib"), meta


app = FastAPI(title="Green Pulse alert API", version=__version__,
              description="PM2.5 alert level for places with few or no sensors. Decision support only.")


@app.get("/health")
def health() -> dict:
    try:
        _, meta = load(str(model_dir()))
        return {"status": "ok", "model_version": meta["version"], "n_features": len(meta["features"]),
                "api_version": __version__}
    except (FileNotFoundError, KeyError) as e:
        raise HTTPException(status_code=503, detail=f"model not available: {e}") from e


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    try:
        model, meta = load(str(model_dir()))
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail="model not available") from e
    w = req.weather
    theta = np.deg2rad(WIND_DIR_DEG[w.wd])
    weather = {"date": req.date, "temp": w.temp, "pres": w.pres, "dewp": w.dewp, "rain": w.rain,
               "wspm": w.wspm, "u": float(-w.wspm * np.sin(theta)), "v": float(-w.wspm * np.cos(theta))}
    X = features_from_request(weather, (req.location.lat, req.location.lon),
                              [s.model_dump() for s in req.sensors])
    pm = float(np.expm1(model.predict(X[meta["features"]]))[0])
    mean3 = float(X["mean3_dist_km"].iloc[0])
    low_cov = mean3 > meta.get("low_coverage_km", SPARSE_KM)
    # In low-coverage areas the model misses more heavy days (Stage 3), so alert
    # thresholds are lowered by a calibrated factor: a precautionary, documented trade-off.
    scale = float(meta.get("low_coverage_threshold_scale", 1.0)) if low_cov else 1.0
    level = int(alert_level(pm / scale))
    warning = None
    if low_cov:
        warning = f"Low sensor coverage (3 nearest sensors on average {mean3:.0f} km away)"
        ratio = meta.get("low_coverage_mae_ratio")
        warning += (f": expected error is about {ratio:.1f}x higher than in the dense network."
                    if ratio else ": expected error is higher than in the dense network.")
    return PredictResponse(
        pm25_estimate=round(pm, 1), alert_level=level, alert_label=ALERT_LABELS[level],
        low_coverage=bool(low_cov), nearest_sensor_km=round(float(X["nn_dist_km"].iloc[0]), 2),
        mean_dist_3_nearest_km=round(mean3, 2), threshold_scale_used=scale,
        model_version=meta["version"], warning=warning,
    )
