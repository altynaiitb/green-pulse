"""Download, load, clean and aggregate the Beijing Multi-Site Air-Quality data (UCI id 501)."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_RAW, HEATING_END, HEATING_START, STATION_NAMES, UCI_URL

POLLUTANTS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
WEATHER = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]

# Meteorological convention: direction the wind blows FROM, clockwise from north.
WIND_DIR_DEG = {
    d: i * 22.5
    for i, d in enumerate(
        ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
         "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    )
}


def _extract_csvs(zip_bytes: bytes, out_dir: Path) -> None:
    """Extract every station CSV, handling the nested zip that UCI ships."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            if name.endswith(".zip"):
                _extract_csvs(zf.read(name), out_dir)
            elif name.endswith(".csv") and "PRSA_Data_" in name:
                (out_dir / Path(name).name).write_bytes(zf.read(name))


def download(data_dir: Path = DATA_RAW, url: str = UCI_URL) -> Path:
    """Download the 12 station CSVs from UCI if they are not already present."""
    data_dir.mkdir(parents=True, exist_ok=True)
    if len(list(data_dir.glob("PRSA_Data_*.csv"))) >= 12:
        return data_dir
    with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310 (fixed public URL)
        _extract_csvs(resp.read(), data_dir)
    n = len(list(data_dir.glob("PRSA_Data_*.csv")))
    if n < 12:
        raise RuntimeError(f"Expected 12 station files, found {n} in {data_dir}")
    return data_dir


def load_raw(data_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Read and concatenate the 12 hourly station files (420,768 rows)."""
    files = sorted(Path(data_dir).glob("PRSA_Data_*_20130301-20170228.csv"))
    if len(files) != 12:
        raise FileNotFoundError(f"Need 12 station CSVs in {data_dir}, found {len(files)}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    return df.drop(columns=["No"])


def clean_hourly(df: pd.DataFrame, max_gap_hours: int = 3) -> pd.DataFrame:
    """Fill only short gaps (<= max_gap_hours) by linear interpolation, per station.

    Long gaps stay missing: inventing many hours of pollution would leak the model's
    assumptions into the data. Wind direction is turned into a u/v vector so that
    daily averages are meaningful (the mean of N and NNW is not S).
    """
    out = []
    for _, g in df.sort_values(["station", "time"]).groupby("station", sort=False):
        g = g.copy()
        num = POLLUTANTS + WEATHER
        g[num] = g[num].interpolate(limit=max_gap_hours, limit_area="inside")
        g["wd"] = g["wd"].ffill(limit=max_gap_hours)
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    theta = np.deg2rad(df["wd"].map(WIND_DIR_DEG).astype(float))
    df["u"] = -df["WSPM"] * np.sin(theta)  # eastward component of the air flow
    df["v"] = -df["WSPM"] * np.cos(theta)  # northward component of the air flow
    return df


def is_heating(dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """True inside the approximate Beijing heating season (15 Nov - 15 Mar)."""
    d = pd.DatetimeIndex(dates)
    md = d.month * 100 + d.day
    start = HEATING_START[0] * 100 + HEATING_START[1]
    end = HEATING_END[0] * 100 + HEATING_END[1]
    return np.asarray((md >= start) | (md <= end))


def daily_station(df: pd.DataFrame, min_hours: int = 18) -> pd.DataFrame:
    """Aggregate hourly data to station-days. A value needs >= min_hours valid hours."""
    df = df.copy()
    df["date"] = df["time"].dt.normalize()
    cols = POLLUTANTS + ["TEMP", "PRES", "DEWP", "WSPM", "u", "v"]
    g = df.groupby(["station", "date"])
    mean = g[cols].mean()
    count = g[cols].count()
    mean = mean.where(count >= min_hours)
    mean["RAIN"] = g["RAIN"].sum(min_count=min_hours)
    night = df[df["hour"] <= 5].groupby(["station", "date"])["PM2.5"].mean()
    noon = df[(df["hour"] >= 12) & (df["hour"] <= 17)].groupby(["station", "date"])["PM2.5"].mean()
    mean["pm_night_ratio"] = (night + 1) / (noon + 1)
    out = mean.reset_index()
    out["heating"] = is_heating(out["date"])
    return out


def daily_city(daily: pd.DataFrame) -> pd.DataFrame:
    """City-wide day table used for regime clustering (Stage 1).

    Each value is the mean over stations with a valid reading. Spatial heterogeneity
    (std of log PM2.5 across stations) is kept because inversions are city-wide while
    local episodes are patchy.
    """
    d = daily.copy()
    d["log_pm25"] = np.log1p(d["PM2.5"])
    agg = d.groupby("date").agg(
        pm25=("PM2.5", "mean"), pm10=("PM10", "mean"), so2=("SO2", "mean"),
        no2=("NO2", "mean"), co=("CO", "mean"), o3=("O3", "mean"),
        temp=("TEMP", "mean"), pres=("PRES", "mean"), dewp=("DEWP", "mean"),
        rain=("RAIN", "mean"), wspm=("WSPM", "mean"), u=("u", "mean"), v=("v", "mean"),
        night_ratio=("pm_night_ratio", "mean"), spatial_sd=("log_pm25", "std"),
        n_stations=("PM2.5", "count"),
    )
    agg = agg[agg["n_stations"] >= 6].copy()
    agg["dpres"] = agg["pres"].diff()
    agg["heating"] = is_heating(agg.index)
    return agg.dropna()


def city_cluster_features(city: pd.DataFrame) -> pd.DataFrame:
    """Transformed features for clustering. Calendar fields are deliberately excluded,
    so that a 'heating season' regime has to emerge from chemistry and weather."""
    f = pd.DataFrame(index=city.index)
    for c in ["pm25", "pm10", "so2", "no2", "co", "o3"]:
        f[f"log_{c}"] = np.log1p(city[c])
    f["pm_ratio"] = city["pm25"] / city["pm10"].clip(lower=1)
    f["temp"] = city["temp"]
    f["dew_depr"] = city["temp"] - city["dewp"]  # small = humid, stagnant air
    f["wspm"] = city["wspm"]
    f["u"] = city["u"]
    f["v"] = city["v"]
    f["dpres"] = city["dpres"]
    f["log_rain"] = np.log1p(city["rain"])
    f["night_ratio"] = np.log(city["night_ratio"])
    f["spatial_sd"] = city["spatial_sd"]
    return f


def station_list() -> list[str]:
    return list(STATION_NAMES)
