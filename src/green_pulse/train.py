"""Train, evaluate and register a deployable alert model (tracked with MLflow).

    python -m green_pulse.train                # downloads data, trains v1 and v2
    python -m green_pulse.train --version v3 --aug-weight 1.0 --low-coverage-scale 0.85

Each version is written to models/<version>/ (model.joblib + metadata.json) and logged as
an MLflow run in mlflow.db (SQLite backend; `mlflow ui --backend-store-uri sqlite:///mlflow.db`).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import __version__, config, data, modeling
from .features import FEATURES, build_rows, split_by_time

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def training_rows(daily: pd.DataFrame, aug_weight: float, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rows = split_by_time(build_rows(daily), config.TEST_START)[0]
    w = np.ones(len(rows))
    if aug_weight > 0:
        aug = split_by_time(build_rows(daily, max_keep=3, seed=seed), config.TEST_START)[0]
        rows = pd.concat([rows, aug], ignore_index=True)
        w = np.r_[w, np.full(len(aug), aug_weight)]
    return rows, w


def evaluate_version(model, daily: pd.DataFrame) -> dict[str, float]:
    """Test-year metrics with the full network and with every sensor within 16 km removed."""
    out = {}
    for tag, r in [("full", 0.0), ("sparse16", 16.0)]:
        te = split_by_time(build_rows(daily, remove_within_km=r), config.TEST_START)[1]
        m = modeling.evaluate(te["pm25"].to_numpy(), modeling.predict_pm25(model, te))
        out.update({f"{tag}_{k}": v for k, v in m.items()})
    return out


def train_version(daily: pd.DataFrame, version: str, aug_weight: float = 0.0, seed: int = 0,
                  low_coverage_scale: float = 1.0, models_dir: Path = config.MODELS_DIR,
                  tracking_uri: str | None = None, notes: str = "",
                  extra_meta: dict | None = None) -> dict:
    rows, w = training_rows(daily, aug_weight, seed)
    model = modeling.fit(rows, seed=seed, sample_weight=w)
    metrics = evaluate_version(model, daily)
    meta = {
        "version": version,
        "package_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": FEATURES,
        "train_period": f"2013-03-01 .. {config.TEST_START} (exclusive)",
        "test_period": f"{config.TEST_START} .. 2017-02-28",
        "aug_weight": aug_weight,
        "seed": seed,
        "alert_thresholds": list(config.ALERT_THRESHOLDS),
        "low_coverage_km": config.SPARSE_KM,
        "low_coverage_threshold_scale": low_coverage_scale,
        "sklearn_version": sklearn.__version__,
        "python": platform.python_version(),
        "n_train_rows": int(len(rows)),
        "metrics": metrics,
        "notes": notes,
        **(extra_meta or {}),
    }
    out = Path(models_dir) / version
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib", compress=3)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri or f"sqlite:///{config.ROOT / 'mlflow.db'}")
        mlflow.set_experiment("green-pulse-alert-model")
        with mlflow.start_run(run_name=version):
            mlflow.log_params({"version": version, "aug_weight": aug_weight, "seed": seed,
                               "low_coverage_threshold_scale": low_coverage_scale,
                               "n_train_rows": len(rows), **modeling.make_model(seed).get_params()})
            mlflow.log_metrics(metrics)
            mlflow.log_artifacts(str(out), artifact_path="model")
            meta["mlflow_run_id"] = mlflow.active_run().info.run_id
        (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    except ImportError:
        meta["mlflow_run_id"] = None
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default=None, help="train only this version")
    ap.add_argument("--aug-weight", type=float, default=0.0, help="weight of sparse-augmented rows")
    ap.add_argument("--low-coverage-scale", type=float, default=0.9,
                    help="alert-threshold factor in low-coverage areas for v2 (chosen in notebook section 3.4)")
    args = ap.parse_args()
    daily = data.daily_station(data.clean_hourly(data.load_raw(data.download())))
    if args.version:
        meta = train_version(daily, args.version, args.aug_weight, low_coverage_scale=args.low_coverage_scale)
        print(json.dumps(meta["metrics"], indent=2))
        return
    for version, scale in [("v1", 1.0), ("v2", args.low_coverage_scale)]:
        meta = train_version(daily, version, args.aug_weight, low_coverage_scale=scale)
        print(version, {k: round(v, 3) for k, v in meta["metrics"].items() if "mae" in k})


if __name__ == "__main__":
    main()
