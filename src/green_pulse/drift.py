"""Stage 4 monitoring: PSI and KS drift tests, and a sensor-degradation simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PSI_WARN = 0.10
PSI_ALERT = 0.25


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index with quantile bins taken from the reference window.

    PSI < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 significant shift.
    Counts get +0.5 (Laplace) smoothing: without it a small window with one empty bin
    produces a huge PSI from sampling noise alone.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("PSI needs non-empty reference and current samples")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    k = len(edges) - 1
    p = (np.histogram(ref, edges)[0] + 0.5) / (len(ref) + 0.5 * k)
    q = (np.histogram(cur, edges)[0] + 0.5) / (len(cur) + 0.5 * k)
    return float(np.sum((q - p) * np.log(q / p)))


def ks(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and p-value."""
    r = stats.ks_2samp(np.asarray(reference, float), np.asarray(current, float))
    return float(r.statistic), float(r.pvalue)


def degrade(series: pd.Series, start: pd.Timestamp, kind: str = "gain",
            rate_per_day: float = 0.01, floor: float = 0.4, noise_sd: float = 0.0,
            seed: int = 0) -> pd.Series:
    """Simulate a failing optical PM sensor from `start` on.

    gain  : sensitivity decays linearly (dust on the optics): reading * max(1 - rate*t, floor)
    stuck : the sensor repeats its last good value
    noise : multiplicative log-normal noise that grows with time
    """
    s = series.copy().astype(float)
    m = s.index >= start
    t = (s.index[m] - start).days.to_numpy().astype(float)
    rng = np.random.default_rng(seed)
    if kind == "gain":
        s[m] = s[m] * np.maximum(1 - rate_per_day * t, floor)
    elif kind == "stuck":
        last = s[~m].dropna().iloc[-1] if (~m).any() else s.dropna().iloc[0]
        s[m] = last
    elif kind == "noise":
        s[m] = s[m] * np.exp(rng.normal(0, rate_per_day * t + noise_sd))
    else:
        raise ValueError(kind)
    return s


def weekly_monitor(values: pd.Series, reference: np.ndarray, window_days: int = 28,
                   bins: int = 5) -> pd.DataFrame:
    """Rolling PSI/KS of `values` (indexed by date) against a fixed reference sample,
    evaluated every 7 days on the last `window_days` days."""
    rows = []
    v = values.dropna()
    for end in pd.date_range(v.index.min() + pd.Timedelta(days=window_days), v.index.max(), freq="7D"):
        w = v[(v.index > end - pd.Timedelta(days=window_days)) & (v.index <= end)]
        if len(w) < 7:
            continue
        stat, p = ks(reference, w.to_numpy())
        rows.append({"date": end, "psi": psi(reference, w.to_numpy(), bins), "ks": stat, "ks_p": p, "n": len(w)})
    return pd.DataFrame(rows)


def rolling_monitor(values: pd.Series, ref_days: int = 90, window_days: int = 28,
                    bins: int = 5, step_days: int = 7, psi_thr: float = PSI_ALERT,
                    ks_p_thr: float = 0.01, ks_thr: float | None = None) -> pd.DataFrame:
    """PSI/KS of the last `window_days` against the `ref_days` immediately before them.

    A rolling reference absorbs slow, legitimate change (sensor relationships drift by a
    few percent per year in this data) while a failing sensor still shows up as a jump.
    The price: a degradation slower than the reference window can be absorbed too.
    Daily environmental data are autocorrelated, so the textbook PSI 0.25 / KS p<0.01
    rules fire far too often; pass thresholds calibrated on healthy data instead
    (see `calibrate_thresholds`). An alarm needs two consecutive hits.
    """
    v = values.dropna().sort_index()
    rows = []
    first = v.index.min() + pd.Timedelta(days=ref_days + window_days)
    for end in pd.date_range(first, v.index.max(), freq=f"{step_days}D"):
        cut = end - pd.Timedelta(days=window_days)
        cur = v[(v.index > cut) & (v.index <= end)]
        ref = v[(v.index > cut - pd.Timedelta(days=ref_days)) & (v.index <= cut)]
        if len(cur) < 14 or len(ref) < 30:
            continue
        stat, p = ks(ref.to_numpy(), cur.to_numpy())
        rows.append({"date": end, "psi": psi(ref.to_numpy(), cur.to_numpy(), bins),
                     "ks": stat, "ks_p": p, "n": len(cur)})
    out = pd.DataFrame(rows)
    if len(out):
        ks_hit = out["ks"] > ks_thr if ks_thr is not None else out["ks_p"] < ks_p_thr
        hit = (out["psi"] > psi_thr) & ks_hit
        out["alarm"] = hit & hit.shift(1, fill_value=False)  # two consecutive checks
    return out


def calibrate_thresholds(healthy_monitors: pd.DataFrame, quantile: float = 0.98) -> dict[str, float]:
    """Thresholds = high quantile of PSI and KS on monitors run over healthy data."""
    return {"psi_thr": float(healthy_monitors["psi"].quantile(quantile)),
            "ks_thr": float(healthy_monitors["ks"].quantile(quantile))}
