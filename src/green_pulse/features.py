"""Feature engineering for the alert model.

The alert model answers the question city officials actually face: *what is the PM2.5
level at a place where we have no working sensor today?* Inputs are local weather
(meteorology is available everywhere) plus readings of the other sensors that are
available, summarised by distance. The same functions are used for training, for the
API and for the drift simulation, so there is one definition of every feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ALERT_THRESHOLDS, SPARSE_KM, STATIONS
from .data import is_heating

WEATHER_FEATURES = [
    "temp", "pres", "dew_depr", "log_rain", "wspm", "u", "v",
    "month_sin", "month_cos", "heating",
]
SPATIAL_FEATURES = [
    "idw_log_pm25", "nn_log_pm25", "nb_log_pm25_sd",
    "nn_dist_km", "mean3_dist_km", "n_within_15km", "n_sensors",
]
FEATURES = WEATHER_FEATURES + SPATIAL_FEATURES
DISTANCE_FEATURES = ["nn_dist_km", "mean3_dist_km", "n_within_15km", "n_sensors"]
TARGET = "y_log_pm25"


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (vectorised)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def distance_matrix(names: list[str] | None = None) -> np.ndarray:
    names = names or list(STATIONS)
    lat = np.array([STATIONS[n][0] for n in names])
    lon = np.array([STATIONS[n][1] for n in names])
    return haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])


def alert_level(pm25) -> np.ndarray:
    """Map daily mean PM2.5 (ug/m3) to alert level 0-3."""
    return np.digitize(np.asarray(pm25, dtype=float), ALERT_THRESHOLDS, right=True)


def spatial_block(pm_log: np.ndarray, dist: np.ndarray, avail: np.ndarray) -> dict[str, np.ndarray]:
    """Summarise neighbour sensors for n rows.

    pm_log, dist, avail: arrays of shape (n, k) - log1p(PM2.5) of k candidate sensors,
    their distance to the target in km, and whether each reading is available.
    Rows with no available sensor get NaN (the gradient-boosting model accepts NaN).
    """
    pm_log = np.where(avail, pm_log, 0.0)
    d = np.where(avail, np.maximum(dist, 0.5), np.inf)  # 0.5 km floor avoids 1/0
    w = np.where(avail, 1.0 / d**2, 0.0)
    wsum = w.sum(axis=1)
    n = avail.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        idw = (w * pm_log).sum(axis=1) / wsum
        order = np.argsort(d, axis=1)
        d_sorted = np.take_along_axis(d, order, axis=1)
        nn_idx = order[:, 0]
        nn_pm = pm_log[np.arange(len(pm_log)), nn_idx]
        k3 = np.minimum(n, 3)
        d3 = np.where(np.arange(d.shape[1])[None, :] < k3[:, None], d_sorted, 0.0)
        mean3 = d3.sum(axis=1) / k3
        mu = (pm_log * avail).sum(axis=1) / n
        sd = np.sqrt(((pm_log - mu[:, None]) ** 2 * avail).sum(axis=1) / n)
    none = n == 0
    out = {
        "idw_log_pm25": idw,
        "nn_log_pm25": nn_pm,
        "nb_log_pm25_sd": sd,
        "nn_dist_km": d_sorted[:, 0],
        "mean3_dist_km": mean3,
        "n_within_15km": (avail & (dist < 15.0)).sum(axis=1).astype(float),
        "n_sensors": n.astype(float),
    }
    for key in ["idw_log_pm25", "nn_log_pm25", "nb_log_pm25_sd", "nn_dist_km", "mean3_dist_km"]:
        out[key] = np.where(none, np.nan, out[key])
    return out


def weather_block(df: pd.DataFrame) -> pd.DataFrame:
    """Weather/calendar features from a station-day table (columns as in data.daily_station)."""
    month = pd.DatetimeIndex(df["date"]).month.to_numpy()
    return pd.DataFrame({
        "temp": df["TEMP"].to_numpy(),
        "pres": df["PRES"].to_numpy(),
        "dew_depr": (df["TEMP"] - df["DEWP"]).to_numpy(),
        "log_rain": np.log1p(df["RAIN"].clip(lower=0)).to_numpy(),
        "wspm": df["WSPM"].to_numpy(),
        "u": df["u"].to_numpy(),
        "v": df["v"].to_numpy(),
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        "heating": df["heating"].astype(float).to_numpy(),
    }, index=df.index)


def build_rows(
    daily: pd.DataFrame,
    targets: list[str] | None = None,
    exclude: set[str] | frozenset[str] = frozenset(),
    max_keep: int | None = None,
    remove_within_km: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per (target station, day): target's weather + summary of the other sensors.

    exclude          sensors never used as neighbours (e.g. the held-out station in LOSO)
    max_keep         if set, keep a random 1..max_keep subset of available neighbours per
                     row (simulates a sparse network; used for augmentation)
    remove_within_km drop every neighbour closer than this (dose-response experiment)
    """
    rng = np.random.default_rng(seed)
    names = list(STATIONS)
    dm = distance_matrix(names)
    pm = daily.pivot(index="date", columns="station", values="PM2.5").reindex(columns=names)
    pm_log = np.log1p(pm.to_numpy())
    dates = pm.index
    targets = targets or names
    frames = []
    for t in targets:
        ti = names.index(t)
        cand = [j for j, n in enumerate(names) if n != t and n not in exclude]
        P = pm_log[:, cand]
        D = np.broadcast_to(dm[ti, cand], P.shape)
        A = ~np.isnan(P)
        if remove_within_km > 0:
            A = A & (D >= remove_within_km)
        if max_keep is not None:
            scores = np.where(A, rng.random(A.shape), np.inf)
            k = rng.integers(1, max_keep + 1, size=len(P))
            rank = np.argsort(np.argsort(scores, axis=1), axis=1)
            A = A & (rank < k[:, None])
        sp = spatial_block(np.nan_to_num(P), D, A)
        own = daily[daily["station"] == t].set_index("date").reindex(dates)
        wb = weather_block(own.reset_index())
        rows = pd.DataFrame(sp, index=range(len(dates)))
        rows = pd.concat([wb.reset_index(drop=True), rows], axis=1)
        rows["station"] = t
        rows["date"] = dates
        rows["pm25"] = own["PM2.5"].to_numpy()
        frames.append(rows)
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["pm25", "temp", "pres", "dew_depr", "wspm", "u", "v", "idw_log_pm25"])
    out[TARGET] = np.log1p(out["pm25"])
    out["level"] = alert_level(out["pm25"])
    out["low_coverage"] = out["mean3_dist_km"] > SPARSE_KM
    return out.reset_index(drop=True)


def features_from_request(weather: dict, target_latlon: tuple[float, float],
                          neighbors: list[dict]) -> pd.DataFrame:
    """Build one feature row from an API request (same definitions as build_rows)."""
    lat0, lon0 = target_latlon
    pm = np.array([[np.log1p(n["pm25"]) for n in neighbors]])
    dist = np.array([[haversine_km(lat0, lon0, n["lat"], n["lon"]) for n in neighbors]])
    sp = spatial_block(pm, dist, np.ones_like(pm, dtype=bool))
    date = pd.Timestamp(weather["date"])
    month = date.month
    row = {
        "temp": weather["temp"],
        "pres": weather["pres"],
        "dew_depr": weather["temp"] - weather["dewp"],
        "log_rain": float(np.log1p(max(weather["rain"], 0.0))),
        "wspm": weather["wspm"],
        "u": weather["u"],
        "v": weather["v"],
        "month_sin": float(np.sin(2 * np.pi * month / 12)),
        "month_cos": float(np.cos(2 * np.pi * month / 12)),
        "heating": float(is_heating(pd.DatetimeIndex([date]))[0]),
    }
    row.update({k: float(v[0]) for k, v in sp.items()})
    return pd.DataFrame([row])[FEATURES]


def split_by_time(rows: pd.DataFrame, test_start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = rows["date"] < pd.Timestamp(test_start)
    return rows[m].reset_index(drop=True), rows[~m].reset_index(drop=True)
