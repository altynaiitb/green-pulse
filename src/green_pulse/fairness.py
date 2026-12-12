"""Stage 3: group error gaps with day-level (block) bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .modeling import HEAVY


def group_metrics(df: pd.DataFrame, group: str = "low_coverage") -> dict[str, float]:
    """Metrics per group (True = sparse) and their gaps (sparse minus dense).

    mae_gap        absolute error gap in ug/m3
    rel_mae_gap    gap in MAE divided by the group's mean PM2.5 (controls for cleaner air)
    fnr_gap        gap in miss rate of heavy-or-worse days (>150): the 'equal opportunity'
                   metric - a missed alert is the harm that matters for public health
    bias_gap       gap in mean signed error (negative = systematic under-estimation)
    """
    out = {}
    for g, name in [(True, "sparse"), (False, "dense")]:
        d = df[df[group] == g]
        err = d["pred"] - d["pm25"]
        heavy = d["pm25"] > HEAVY
        out[f"mae_{name}"] = float(err.abs().mean())
        out[f"rel_mae_{name}"] = float(err.abs().mean() / d["pm25"].mean())
        out[f"fnr_{name}"] = float((d.loc[heavy, "pred"] <= HEAVY).mean()) if heavy.any() else np.nan
        out[f"bias_{name}"] = float(err.mean())
    for m in ["mae", "rel_mae", "fnr", "bias"]:
        out[f"{m}_gap"] = out[f"{m}_sparse"] - out[f"{m}_dense"]
    out["mae_ratio"] = out["mae_sparse"] / out["mae_dense"]
    return out


def bootstrap_ci(df: pd.DataFrame, fn=group_metrics, n_boot: int = 1000, seed: int = 0,
                 cluster: str = "date", **kw) -> pd.DataFrame:
    """95% percentile CI by resampling whole days (all stations of a day stay together),
    which respects the strong spatial correlation between stations on the same day."""
    rng = np.random.default_rng(seed)
    point = fn(df, **kw)
    groups = df.groupby(cluster).indices
    keys = list(groups)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), len(keys), replace=True)
        idx = np.concatenate([groups[keys[i]] for i in pick])
        boots.append(fn(df.iloc[idx], **kw))
    b = pd.DataFrame(boots)
    return pd.DataFrame({"estimate": pd.Series(point), "ci_low": b.quantile(0.025),
                         "ci_high": b.quantile(0.975)})


def proxy_scores(df: pd.DataFrame, features: list[str], group: str = "low_coverage") -> pd.Series:
    """How well each single feature identifies the sparse group (AUC, folded to >= 0.5).
    A high-AUC feature that is NOT a distance feature is a proxy for 'where you live'."""
    y = df[group].astype(int).to_numpy()
    s = {}
    for f in features:
        x = df[f].to_numpy()
        ok = ~np.isnan(x)
        a = roc_auc_score(y[ok], x[ok])
        s[f] = max(a, 1 - a)
    return pd.Series(s).sort_values(ascending=False)
