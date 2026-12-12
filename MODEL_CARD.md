# Model Card: Green Pulse PM2.5 alert model (v2)

**Owner:** Туреханова Алтынай Багдатовна (ML II RK2, Project 6) · **Date:** December 2026 · **Serving:** `models/v2`, rollback `models/v1`

**Model.** Gradient-boosted trees (scikit-learn `HistGradientBoostingRegressor`, 300 iterations, learning rate 0.05) predicting log daily-mean PM2.5 at a location. Inputs: local weather (temperature, pressure, dew-point depression, rain, wind vector), season, and a summary of the *other* available sensors (IDW mean, nearest reading, spread, distance to nearest, mean distance to the 3 nearest, sensor counts). Output: PM2.5 estimate and an alert level (0: ≤ 75, 1: 75–150, 2: heavy 150–250, 3: severe > 250 µg/m³). **v2 = v1 + a coverage-aware threshold:** where the 3 nearest sensors are on average > 15 km away, alert thresholds are multiplied by 0.9.

**Intended use.** Decision support for daily air-quality advisories at locations *without a working sensor* inside a monitored city (validated for Beijing, 2013–2017). **Not intended for:** replacing sensors, regulatory compliance, individual medical decisions, hourly forecasting, or other cities without re-validation.

**Data.** UCI Beijing Multi-Site Air-Quality (12 sites, hourly, CC BY 4.0), aggregated to 17,293 station-days. Training: Mar 2013 – Feb 2016. Test: Mar 2016 – Feb 2017 (never used for training or tuning).

**Performance** (test year, all numbers in `reports/results.json`).

| | full network | sensors within 16 km removed |
|---|---|---|
| MAE, µg/m³ | 7.09 | 13.16 |
| severe-day recall / precision | 0.84 / 0.90 | 0.62 / 0.87 |
| heavy-or-worse recall | 0.93 | 0.80 |

**Disaggregated evaluation** (leave-one-station-out, 95% day-block bootstrap CI):

| group | MAE | heavy-day miss rate, standard threshold | with v2 threshold |
|---|---|---|---|
| dense coverage (8 urban stations) | 6.96 [6.29, 7.68] | 6.5% [3.4, 10.2] | 6.5% |
| low coverage (Changping, Dingling, Huairou, Shunyi) | 9.97 [8.93, 11.09] | 12.5% [7.0, 19.3] | 5.6% [2.0, 10.0] |
| low coverage × heating season | 14.1 [11.7, 17.1] | 10.6% [5, 19] | n/a |

The v2 threshold equalises the miss rate (gap −0.9 points, CI [−5.5, +4.5]). The cost is false alarms in low-coverage areas rising from 1.2% to 3.2% of non-heavy days; overall alert accuracy falls from 98.1% to 97.8%.

**Ethical considerations.**
* *Who could be harmed:* residents of suburban districts, who live where sensors are sparse. They are **under-warned**: they get larger errors and more missed heavy days. The people at highest risk are those who rely on advisories: children, older people, people with respiratory or cardiac conditions, and outdoor workers. False alarms also cost something (cancelled outdoor activity, lost trust), which is why the threshold change is small and documented.
* *Proxy:* removing the distance features does not remove location. Surface pressure (low-coverage stations sit about 4 hPa lower, on the foothills) and other inputs identify the low-coverage group with AUC 0.785, and the "unaware" model keeps the gap (MAE ratio 1.46).
* *Dependence on the network:* one faulty sensor corrupts its neighbours' estimates. A stuck urban sensor nearly triples their error. The sensor-health monitor detects gain loss and stuck sensors in 5–15 weeks, but **not** pure-noise failures.

**Caveats.** Data end in Feb 2017, and Beijing's emissions have changed since, so the model must be revalidated before any current use. Station coordinates are approximate. The low-coverage group contains only 4 stations, so CIs for miss rates are wide. Synthetic augmentation (Stage 2) is *not* used in the served model.

**Would I sign it?** Yes, for decision support with the low-coverage warning shown to users and the precautionary threshold, and with monitoring in place. No, if it were used to justify *not* installing sensors: the dose-response analysis shows that the model cannot recover information that a missing sensor would have measured.
