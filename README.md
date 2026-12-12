# Green Pulse: where there are no sensors, the model is blind

**Machine Learning II, Final Research Project (RK2), Project 6 "Green Pulse (Air Quality)"**
Туреханова Алтынай Багдатовна · instructor Kaussylkhanova A.T.

> **Thesis:** *Where there are no sensors, the model is blind, and the blind spot is not random.*

City sensors in Beijing are unevenly placed. This project estimates the daily PM2.5 alert level at a place **from local weather and whatever other sensors are available**, and then asks who pays for the missing sensors.

| | Main result (test year Mar 2016 – Feb 2017, numbers from `reports/results.json`) |
|---|---|
| **Stage 1** | 3 pollution regimes (clean/ventilated, warm-season photochemical, heating-season stagnant). k-means is stable (bootstrap ARI 0.957 ± 0.020), **but** a structure-free Gaussian blob reaches 68% of the real silhouette: the regimes are modes of a continuum. |
| **Stage 2** | A conditional VAE (β = 0.5, chosen by a β sweep) and a conditional WGAN-GP generate severe (> 250 µg/m³) episodes. Augmentation raises severe-day recall by 4–6 points and lowers precision by 3–7 points. Only the CVAE gains F1 consistently (+1.4 ± 0.2 points over 5 seeds). SMOTE is close, but a third of its rows are near-copies of training rows. |
| **Stage 3** | Leave-one-station-out: error is **1.43× higher [1.34, 1.54]** where sensors are sparse, and heavy days are missed **12.5% vs 6.5%** of the time. Deleting sensors around urban stations raises their error from 7 to 18 µg/m³, so sparsity causes the error by itself. A coverage-aware alert threshold (s = 0.9) closes the miss-rate gap at +2 points of false alarms. |
| **Stage 4** | FastAPI + Docker + 17 tests + CI + MLflow. A sensor-health monitor with PSI/KS **calibrated** for autocorrelated data (the textbook PSI 0.25 fires on 45% of healthy weeks) detects failing sensors in 5–15 weeks with about 1% false alarms, but misses pure-noise failures. |
| **Stage 5** | Google Flu Trends case study and the essay "My project in 2030" are in [`REPORT.md`](REPORT.md). |

## Repository

```
green-pulse/
├── notebooks/green_pulse.ipynb   # the whole study, Stages 1-4, executed, runs in Colab
├── src/green_pulse/
│   ├── data.py          # download (UCI), cleaning, daily aggregation
│   ├── features.py      # one definition of every feature, shared by training, API and monitoring
│   ├── clustering.py    # Stage 1: model selection, bootstrap stability, null models
│   ├── generative.py    # Stage 2: conditional VAE, conditional WGAN-GP, FD, C2ST, mode coverage, DCR, SMOTE
│   ├── modeling.py      # alert model (gradient boosting on log PM2.5) + metrics
│   ├── fairness.py      # Stage 3: group gaps, day-block bootstrap CIs, proxy scores
│   ├── drift.py         # Stage 4: PSI, KS, sensor-degradation simulator, rolling monitor
│   ├── train.py         # train + evaluate + register a model version (MLflow)
│   └── api.py           # FastAPI: /health, /predict
├── models/v1, models/v2 # served model versions (joblib + metadata.json)
├── tests/               # 17 pytest tests (API, features, drift, data)
├── reports/results.json # every number quoted in REPORT.md / MODEL_CARD.md
├── reports/figures/     # all figures
├── REPORT.md            # report: problem, data, methods, results, limitations, case study, essay
├── MODEL_CARD.md
├── Dockerfile, requirements.txt, requirements-api.txt, pyproject.toml
└── .github/workflows/ci.yml   # lint -> test -> build + container smoke test
```

## How to run

**Colab (recommended):** [open the notebook in Colab](https://colab.research.google.com/github/altynaiitb/green-pulse/blob/main/notebooks/green_pulse.ipynb), then *Runtime → Run all*. CPU is enough; the full run takes about 13 minutes on 2 CPU cores. The data (8 MB) are downloaded from UCI automatically.

**Locally:**
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute notebooks/green_pulse.ipynb   # full study
python -m green_pulse.train        # (with PYTHONPATH=src) retrain and register v1, v2 only
pytest -q && ruff check src tests
mlflow ui --backend-store-uri sqlite:///mlflow.db                     # browse runs
```

**Reproducibility.** Seeds are fixed everywhere (`config.SEEDS = 0..4`). Results that depend on randomness are mean ± std over 5 runs. Every number in the report is written to `reports/results.json` by the notebook. The chronological split keeps the last 12 months (from 2016-03-01) out of all training.

## API

```bash
docker build -t green-pulse .
docker run -p 8000:8000 green-pulse            # serves models/v2
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "date": "2016-12-20",
  "location": {"lat": 40.328, "lon": 116.628},
  "weather": {"temp": -3.1, "pres": 1021, "dewp": -6, "rain": 0, "wspm": 0.9, "wd": "SW"},
  "sensors": [{"station_id": "Shunyi", "lat": 40.127, "lon": 116.655, "pm25": 310},
              {"station_id": "Dingling", "lat": 40.292, "lon": 116.220, "pm25": 280}]}'
```
The response contains the PM2.5 estimate, the alert level (0–3), a `low_coverage` flag with a warning, and the model version. Pydantic validates ranges (Beijing coordinates only, PM2.5 0–1500, the dew point cannot exceed the temperature, 16 compass directions, 1–50 sensors). Interactive docs are at `/docs`.

## CI (`.github/workflows/ci.yml`)
1. **lint:** `ruff check src tests`.
2. **test:** `pytest`: 17 tests. They cover the API contract and validation, alert-level boundaries, IDW features, **training/serving feature parity**, PSI/KS behaviour, the degradation simulator, cleaning rules, and loading the committed model with the pinned scikit-learn.
3. **build:** `docker build`, start the container, call `/health` and `/predict`.

*What CI does not check:* model quality on new data, data drift, or whether the committed model is the one the notebook produced. Those are monitoring and review tasks, not unit tests.

## Monitoring and rollback plan

**Monitoring** (implemented in `drift.py`, evaluated in notebook §4.2):
* *Input drift:* weekly PSI/KS of the inputs against the training distribution. It is informative only, because it fires every winter (data drift, not failure).
* *Sensor health:* for each sensor, the residual is its reading minus the model's estimate from the other sensors, with the day's median residual removed. A 28-day window is compared with the previous 90 days. The thresholds (PSI > 1.75 and KS > 0.64, the 98th percentile on healthy training data) are calibrated, and an alarm needs 2 consecutive weekly hits.

**Rollback triggers**
1. `/health` fails, or more than 1% of requests return 5xx after a deployment.
2. A sensor-health alarm fires on 2 or more sensors in the same week (suggests a model or data-pipeline problem, not a single bad sensor).
3. Shadow evaluation on sensor sites over 28 days: MAE > 1.25 × the validation MAE (7.1 µg/m³), or a heavy-day miss rate above 10% in the dense network.

**Rollback steps**
1. Switch the model version without rebuilding: both versions ship in the image.
   `docker run -e MODEL_VERSION=v1 -p 8000:8000 green-pulse`, or redeploy the previous image tag `green-pulse:<previous-git-sha>`.
2. Verify: `curl /health` must report `"model_version": "v1"`, then repeat the smoke request from CI.
3. *Single faulty sensor (trigger from the health monitor):* a model rollback does not help. Drop the flagged sensor from the `sensors` list that callers send (data-level rollback) until it is recalibrated. In the simulation, a stuck urban sensor nearly triples its neighbours' error.
4. Record the incident: which version, which trigger, and the MLflow run IDs of both versions (`mlflow.db`).
5. Fix forward: retrain as a new version (`python -m green_pulse.train --version v3 ...`). It goes through CI and is promoted only after a 28-day shadow comparison with the serving version.

## Demo (video, up to 2 min)
1. `docker run -p 8000:8000 green-pulse`, open `localhost:8000/docs`.
2. Send the example for Huairou with two neighbours. Show `low_coverage: true` and the warning.
3. Send the same request with a sensor 1 km away. Show the dense regime and the standard threshold.
4. Send an invalid request (dew point above temperature) and show the 422 response.
5. Restart with `-e MODEL_VERSION=v1` and show `/health` (rollback).

## Data
Beijing Multi-Site Air-Quality Data, UCI Machine Learning Repository, id 501 (Zhang et al., 2017), licence CC BY 4.0. 12 monitoring sites, hourly, 1 Mar 2013 – 28 Feb 2017. Public, aggregated, with no personal data. Station coordinates in `config.py` are approximate (±1 km).

## Use of AI tools
I used an AI assistant (Claude, Anthropic) to help structure the code, debug, and draft parts of the text of this README, the report and the Model Card. All experiments were run from this repository, and I reviewed the results and can explain and reproduce each of them.
