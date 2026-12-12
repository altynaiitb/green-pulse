"""The alert model: gradient boosting on log PM2.5, plus evaluation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .config import ALERT_THRESHOLDS
from .features import FEATURES, TARGET, alert_level

SEVERE = ALERT_THRESHOLDS[2]  # 250 ug/m3
HEAVY = ALERT_THRESHOLDS[1]   # 150 ug/m3


def make_model(seed: int = 0) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
        l2_regularization=1.0, early_stopping=False, random_state=seed,
    )


def fit(rows: pd.DataFrame, seed: int = 0, features: list[str] = FEATURES,
        sample_weight: np.ndarray | None = None) -> HistGradientBoostingRegressor:
    model = make_model(seed)
    model.fit(rows[features], rows[TARGET], sample_weight=sample_weight)
    model.feature_names_ = list(features)
    return model


def predict_pm25(model, rows: pd.DataFrame) -> np.ndarray:
    feats = getattr(model, "feature_names_", FEATURES)
    return np.expm1(model.predict(rows[feats]))


def evaluate(y_true_pm: np.ndarray, y_pred_pm: np.ndarray) -> dict[str, float]:
    """MAE, and recall/precision of 'severe' (>250) and 'heavy or worse' (>150) alerts."""
    y, p = np.asarray(y_true_pm), np.asarray(y_pred_pm)
    out = {"mae": float(np.mean(np.abs(y - p))),
           "level_accuracy": float(np.mean(alert_level(y) == alert_level(p)))}
    for name, thr in [("severe", SEVERE), ("heavy", HEAVY)]:
        t, q = y > thr, p > thr
        tp = np.sum(t & q)
        out[f"{name}_recall"] = float(tp / max(t.sum(), 1))
        out[f"{name}_precision"] = float(tp / max(q.sum(), 1))
        r, pr = out[f"{name}_recall"], out[f"{name}_precision"]
        out[f"{name}_f1"] = float(2 * r * pr / (r + pr)) if r + pr > 0 else 0.0
    sev = y > SEVERE
    out["severe_mae"] = float(np.mean(np.abs(y[sev] - p[sev]))) if sev.any() else float("nan")
    return out
