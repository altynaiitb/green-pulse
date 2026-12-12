# Green Pulse: where there are no sensors, the model is blind

**Machine Learning II · Final Research Project (RK2) · Project 6 "Green Pulse (Air Quality)"**
Туреханова Алтынай Багдатовна · instructor Kaussylkhanova A.T. · December 2026

Every number below is produced by `notebooks/green_pulse.ipynb` and stored in `reports/results.json`. Figures are in `reports/figures/`. Uncertainty is given as mean ± std over 5 seeds, or as a 95% bootstrap interval in brackets.

## 1. Problem and thesis

Air-quality decisions (school closures, outdoor-work limits, public warnings) are made for a whole city, but the sensors are not evenly spread. In Beijing's national monitoring network, 8 of 12 stations sit in the dense urban core. The other 4 (Changping, Dingling, Huairou, Shunyi) are in the suburbs, and their three nearest neighbours are on average 21–31 km away. For a district without a working sensor, the only estimate comes from a model that combines local weather with the readings of the sensors that exist.

**Thesis:** *Where there are no sensors, the model is blind, and the blind spot is not random.* To support it, I need to show that (a) the error grows where sensors are sparse, (b) sparsity itself causes this, not some other property of those places, and (c) the affected places are a systematic group, not a random one.

## 2. Data

Beijing Multi-Site Air-Quality Data (UCI #501, CC BY 4.0): 12 stations, hourly PM2.5, PM10, SO₂, NO₂, CO, O₃ and weather, 1 Mar 2013 – 28 Feb 2017, 420,768 rows. 2.1% of hourly PM2.5 values are missing. Gaps of ≤ 3 hours are interpolated; longer gaps stay missing, because inventing pollution would hide the blind spots under study. A station-day needs ≥ 18 valid hours, which gives 17,293 usable station-days. Wind direction is converted into a (u, v) vector. PM2.5 peaks in the heating season, November–March (Fig. 01).

**Split.** Chronological: training is Mar 2013 – Feb 2016, test is **Mar 2016 – Feb 2017** (12,970 / 4,323 station-days). The test year is used only for final evaluation.

**Alert model** (Stages 2–4). It estimates a station's daily PM2.5 *without using its own sensor*. The 17 inputs are local weather (temperature, pressure, dew-point depression, rain, wind u/v), season (month on a circle, a heating flag), and a summary of the *other available* sensors: inverse-distance-weighted (IDW) log PM2.5, the nearest sensor's reading, the spread between sensors, the distance to the nearest sensor, the mean distance to the 3 nearest, and sensor counts. The model is gradient boosting (`HistGradientBoostingRegressor`) on log PM2.5. Alert levels follow the Chinese AQI breakpoints: ≤ 75, 75–150, heavy 150–250, **severe > 250 µg/m³** (3.4% of training days). One function (`features.py`) builds the features for training, the API and monitoring, and a unit test checks that training and serving rows are identical.

## 3. Stage 1: pollution regimes (unsupervised learning)

**Set-up.** 1,456 city-wide days, each described by 16 standardized features (log pollutants, PM2.5/PM10 ratio, temperature, dew-point depression, wind, pressure change, rain, night/afternoon ratio, spread between stations). The calendar was **excluded**, so that seasons have to emerge from the data. Methods: k-means, Gaussian mixture (GMM) and Ward agglomerative clustering. Dimensionality reduction: PCA and t-SNE.

**Choosing k.** Four criteria for k = 2…8 (silhouette, Calinski–Harabasz, Davies–Bouldin, GMM-BIC) and stability over 20 bootstrap samples (ARI). The criteria disagree. Silhouette and CH prefer k = 2, a trivial clean/polluted split, with k = 3 second. Davies–Bouldin is nearly flat for k = 3–7, and BIC keeps falling until k ≈ 5. I chose **k = 3** because it is the most stable solution: k-means bootstrap ARI **0.957 ± 0.020**, against 0.705 for k = 4. With 5 different seeds, k-means returns the identical partition (ARI 1.000) with silhouette 0.202.

**Regimes** (Fig. 02, Fig. 03):

| regime | days | PM2.5 | SO₂ | O₃ | temp. | wind | when |
|---|---|---|---|---|---|---|---|
| clean / ventilated | 369 | 28 | 8.6 | 53 | 9 °C | 2.6 m/s | all seasons |
| warm-season photochemical | 655 | 67 | 8.7 | 80 | 22 °C | 1.5 m/s | Apr–Oct |
| heating-season stagnant (inversion) | 432 | 144 | 33.0 | 25 | 5 °C | 1.3 m/s | Nov–Mar |

In plain language. On *clean* days a strong north-westerly wind flushes the basin. In the *warm season* particles are moderate, but ozone is highest, because the problem shifts to photochemistry. On *stagnant winter* days, cold and humid air with weak wind traps emissions from coal and biomass heating (SO₂ is about 4× higher). This regime contains every severe city-day.

**Agreement between methods is weak.** The ARI between k-means and GMM is 0.09 (0.50 when GMM is fitted on the first 5 principal components), between k-means and Ward 0.29, and Ward's bootstrap ARI is only 0.38. The regimes are useful summaries, but their borders depend on the algorithm.

**The trap (null model).** I generated data with **no clusters**: (1) one Gaussian blob with the real mean and covariance, and (2) the real columns shuffled independently. The same pipeline (k-means, k = 3) was run 20 times on each (Fig. 04). The blob reaches a silhouette of **0.137 ± 0.005**, which is **68%** of the real 0.202, and its t-SNE map also shows three neat groups. The real data beat the null by about 13 null standard deviations, so the regimes are not an artefact. But a silhouette around 0.2 is not proof of discrete groups: the regimes are **modes of a continuum**, which the PCA plot shows directly. t-SNE distances and gaps carry no meaning; only PCA distances are real distances.

## 4. Stage 2: generating severe episodes (VAE and GAN)

**Question.** Severe days are rare (438 training rows). Can generative models produce realistic severe episodes, and does adding them help the alert model catch severe days?

**Models.** Both generate *complete training rows* (17 features + target), conditioned on the alert level. They are a **conditional VAE** (6-d latent space) and a **conditional WGAN-GP** (gradient penalty 10, 5 critic steps). Training batches are partially class-balanced. Generated rows are mapped back to valid values: months are snapped to calendar months, and the network geometry is snapped to real sensor configurations.

**β sweep** (β ∈ {0.1, 0.5, 1, 2, 4, 8}, 3 seeds each, Fig. 05). As β grows, reconstruction error rises and KL falls. From β = 2 on, latent dimensions switch off (6 → 4 → 2 → 1 active), which is posterior collapse, and the Fréchet distance of generated severe rows explodes (from 0.56 at β = 0.5 to 9.4 at β = 8). β was chosen by the lowest Fréchet distance: **β = 0.5**.

**Latent space and interpolation** (Fig. 06–07). The decoder receives the alert level as a condition, so z does not need to encode pollution, and severe days are spread through the latent space. Walking from a clean summer day to a severe winter day, the generated PM2.5 rises smoothly. The other variables are not all monotonic along the path, so a straight line in latent space is a diagnostic, not a physical trajectory.

**Quality and mode collapse** (seed 0, severe rows, 10 k-means modes of the real severe data):

| | Fréchet dist. ↓ | C2ST AUC (0.5 = indistinguishable) | modes covered | diversity ratio | truly severe |
|---|---|---|---|---|---|
| CVAE | 0.551 | 0.992 | 9/10 | 0.85 | 98% |
| WGAN-GP | 0.704 | 0.974 | 9/10 | 0.98 | 89% |
| SMOTE | 0.034 | 0.489 | 10/10 | 0.96 | 100% |
| *real test year (reference)* | 2.018 | 0.962 | 6/10 | 0.88 | – |

The GAN **has not collapsed**: it covers 9 of 10 real modes, and its samples are as diverse as real ones. Its weakness is conditional fidelity, since about 1 in 8 of its "severe" samples is not severe. A classifier can still separate synthetic from real rows, but it can also separate *real* severe days of 2016/17 from earlier years (AUC 0.96), so the reference point is not 0.5.

**Train on synthetic, test on real** (5 seeds). A model trained only on synthetic rows reaches MAE 8.47 ± 0.27 (CVAE) and 9.00 ± 0.57 (WGAN-GP), against 7.09 for real data. The synthetic data carry most of the signal, but not all of it.

**Does augmentation help?** (Fig. 09) For each of 5 seeds, I added about 880 synthetic severe rows (2 × the real count) to the real training data:

| | severe recall | severe precision | severe F1 | MAE |
|---|---|---|---|---|
| no augmentation | 0.840 | 0.903 | 0.870 | 7.09 |
| SMOTE | 0.899 ± 0.003 | 0.859 ± 0.013 | 0.878 ± 0.007 | 7.02 |
| CVAE | 0.892 ± 0.008 | 0.877 ± 0.005 | **0.884 ± 0.002** | 7.11 |
| WGAN-GP | 0.899 ± 0.011 | 0.836 ± 0.023 | 0.866 ± 0.014 | 7.09 |

All three methods catch **4–6 more severe days out of 100**, consistently across seeds, and pay with a loss in precision (−3 to −7 points). Only the CVAE improves F1 in a way that holds across all 5 seeds, and only slightly: **+1.4 ± 0.2 points** (SMOTE +0.8 ± 0.7, WGAN-GP −0.4 ± 1.4). The honest conclusion is that synthetic data mainly move the model to a different operating point; they barely make it better. A lower alert threshold would buy a similar trade.

**Nearest-neighbour privacy check.** For each synthetic row I measured the distance to the closest real training row and compared it with the same distance for real held-out days. SMOTE: **31% near-copies** and 97% of rows closer than the 5th percentile of new real days, because it only interpolates real rows. WGAN-GP: no near-copies, and 1.8% closer than that percentile, the same as new data. CVAE: no near-copies, 17% closer than that percentile, so it sits somewhat closer to its training data. The data contain no people, but the same test would catch memorisation on personal data.

## 5. Stage 3: bias, does the error grow where sensors are sparse?

**Set-up: leave-one-station-out (LOSO).** For each station, the model is trained on the other 11 stations (training years), with that station removed from every neighbour set. It then estimates the station for the whole test year from the remaining sensors. This is exactly the situation of a district without a sensor. **Groups:** *low coverage* (mean distance to the 3 nearest sensors > 15 km; the 4 suburban stations) versus *dense*. CIs come from 1,000 bootstrap resamples **of whole days**, because errors at different stations on the same day are correlated.

**Fairness metrics** (Fig. 10):

| metric | low coverage | dense | gap | 95% CI |
|---|---|---|---|---|
| MAE, µg/m³ | 9.97 | 6.96 | ratio **1.43** | [1.34, 1.54] |
| relative MAE (MAE / mean PM2.5) | 14.5% | 8.4% | +6.1 pts | [5.2, 7.1] |
| heavy-day miss rate (FNR, > 150), *equal opportunity* | 12.5% | 6.5% | **+6.1 pts** | [0.5, 12.6] |
| mean signed error | +0.9 | −0.7 | +1.6 | [0.9, 2.3] |

The suburban air is cleaner, so the *relative* gap is even larger than the absolute one.

**Intersectional subgroup: coverage × season.**

| | dense, non-heating | dense, heating | low, non-heating | **low, heating** |
|---|---|---|---|---|
| MAE | 5.8 [5.3, 6.4] | 9.2 [7.7, 11.1] | 7.9 [7.2, 8.6] | **14.1 [11.7, 17.1]** |
| heavy-day miss rate | 10.7% | 3.9% | 16.0% | 10.6% |

The worst cell is *suburbs in the heating season*, which is exactly when severe episodes happen. Its error is 2.4× the dense summer error. Miss rates are noisy in all cells (only 50–254 heavy days per cell). By regime, the gap appears everywhere (ratio 1.33–1.51) and is largest in absolute terms on stagnant inversion days (18.8 vs 12.6 µg/m³).

**Is it sparsity, or just the suburbs? A dose-response experiment** (Fig. 11). The 8 urban stations were kept, and at test time every neighbour within *r* km was switched off. The station, the days and the model stay the same; only the network changes. When the mean distance to the 3 nearest sensors grows from 7.5 to 37 km, **the MAE grows from 7.0 to 17.9 µg/m³ and the heavy-day miss rate from 6% to 32%.** Sparsity causes the error by itself.

**Proxy feature.** If the distance features are removed ("fairness through unawareness"), can the model still tell where it is? **Surface pressure** is the strongest single proxy (AUC 0.58). Three of the four suburban stations sit on the northern foothills, about 4 hPa lower than the city (1007.6–1007.8 vs 1011–1013 hPa). All non-distance features together identify the low-coverage group with **AUC 0.785**. The unaware model keeps the gap: MAE ratio 1.46 [1.36, 1.57], and a miss-rate gap of 9.4 points, even larger. Removing distance only removes the model's ability to know that it is uncertain.

**Mitigation and trade-off** (Fig. 12).
* *A: coverage-aware alert threshold (deployed).* In low-coverage areas an alert is issued if the estimate exceeds 150·s. Lowering s from 1.0 to 0.6 traces the trade-off. At **s = 0.9** the suburban miss rate falls from 12.5% to **5.6% [2.0, 10.0]**, which is equal to the city's 6.5% (gap −0.9 pts, CI [−5.5, +4.5]). The cost is that suburban false alarms rise from 1.2% to 3.2%, and overall alert accuracy falls from 98.1% to 97.8%. For public health this is the trade I accept: a false alarm costs less than a missed severe day.
* *B: sparsity-aware reweighing (rejected).* Training rows were duplicated with random 1–3-sensor subsets, weighted λ ∈ {0.5, 1, 2}, 5 seeds each. The MAE gap stayed within noise (3.01 → 2.94–3.18 µg/m³), and the miss-rate gap fell only slightly (6.1 → 4.3–4.7 pts). A model cannot recover information that a missing sensor would have measured.

**Answer to the thesis.** The blind spot exists (the CIs exclude parity), it is caused by sparsity (dose-response), and it is not random: it falls on suburban districts, which are also identifiable through proxies. **The real fix is a sensor, not a model.** The analysis shows where to put one: in the suburbs, as a priority for the heating season.

## 6. Stage 4: deployment and monitoring (MLOps)

* **Versions** (`python -m green_pulse.train`, logged to MLflow `mlflow.db`): **v1** is the baseline regressor with standard thresholds; **v2** is the same regressor with the coverage-aware threshold s = 0.9 (served). Test year with the full network: MAE 7.09, severe recall 0.84 / precision 0.90, heavy recall 0.93. With every sensor within 16 km removed: MAE 13.2, severe recall 0.62.
* **API** (FastAPI): `/health`; `/predict` takes the date, location, weather and a list of available sensors, and returns the PM2.5 estimate, the alert level, a **low-coverage flag with a warning** and the model version. Pydantic validates value ranges, Beijing coordinates, 1–50 sensors and that the dew point is not above the temperature.
* **Docker** (python 3.12-slim, non-root user, healthcheck). There are **17 pytest tests**, including training/serving feature parity and loading the committed model. **GitHub Actions** runs ruff → pytest → docker build and a smoke test of the container.
* **Drift simulation** (Fig. 13). Four sensor failures were simulated from 1 Sep 2016 at an urban sensor (Dongsi) and a suburban one (Huairou): sensitivity loss of 1%/day and 0.3%/day, a stuck sensor, and growing noise.
  * *Input drift.* PSI of the network-mean PM against the training data exceeds 0.25 in **45% of weeks with no failure at all**. That is seasonal data drift. A PSI alarm on inputs alone says "winter", not "failure".
  * *Sensor-health monitor.* For each sensor, the residual is its reading minus the model's estimate from the others, with the day's common error removed. A 28-day window is compared with the previous 90 days by PSI and KS. On healthy data the median PSI is already **0.30**, because daily data are autocorrelated, so the textbook rule fires constantly. I therefore **calibrated** the thresholds on healthy training data at the 98th percentile (PSI > 1.75, KS > 0.64, two consecutive weeks). Result: ≤ 6 false alarms in 598 weekly checks. A 1%/day gain loss and a stuck sensor are detected after **35 days** at Dongsi and **42 days** at Huairou; the slow 0.3%/day decay after 56 and 105 days. **Pure noise was never detected**, because KS does not react to a change of spread; the next step is a variance test (Levene).
  * *Why it matters.* A faulty sensor corrupts its neighbours' estimates: a stuck Dongsi sensor raises their MAE from 8.0 to 21.9 µg/m³.
* **Rollback plan** (README): triggers (health failures, alarms on ≥ 2 sensors, MAE > 1.25 × validation in a 28-day shadow evaluation); switch `MODEL_VERSION=v1` or the previous image tag; for a single faulty sensor, drop it from the inputs (data-level rollback); fix forward as v3 through CI.

## 7. Limitations

* **Four low-coverage stations.** The group comparison rests on 4 stations. CIs account for day-to-day variation, not for which stations happen to be in the group. The dose-response experiment partly compensates for this.
* **2013–2017 data.** Beijing's emissions dropped sharply after 2017. The numbers describe that period, and the model would need revalidation today.
* **Approximate coordinates** (±1 km). Weather comes from the nearest weather station, not from the exact site.
* **Synthetic rows are tabular summaries**, not physically simulated episodes. Their C2ST is far from 0.5.
* **The drift monitor misses noise failures**, and its detection floor is 35 days.
* The alert model estimates the *same* day from other sensors (nowcasting). It does not forecast.

## 8. Stage 5a: case study, Google Flu Trends

Google Flu Trends (GFT, 2008–2015) estimated influenza activity in the United States from search queries, 1–2 weeks ahead of CDC surveillance reports. In February 2013 it made headlines for the wrong reason: at the peak of the 2012/13 season it estimated roughly twice the share of flu-related doctor visits that the CDC reported. Lazer et al. (2014, *Science*) showed that this was not a one-off. GFT had overestimated flu in 100 of 108 weeks from August 2011, its errors were autocorrelated, and it had completely missed the non-seasonal 2009 H1N1 pandemic. Simply projecting three-week-old CDC data forward did better. The authors named two causes. The first is **"big data hubris"**: treating big data as a substitute for, rather than a supplement to, traditional measurement. The second is **"algorithm dynamics"**: the search engine itself kept changing (for example through suggested searches), so the relationship the model had learned drifted under it. Early GFT was, in their words, "part flu detector, part winter detector".

**What it means for my project.** I see four direct parallels.
1. *Supplement, not substitute.* GFT was meant to replace slow measurement with cheap signals. My model is tempting in the same way: why install a sensor in Huairou if the model can estimate it? The dose-response experiment answers that the error grows from 7 to 18 µg/m³ as sensors disappear. The model supplements a sensor network; it cannot replace one. The Model Card states that I would not sign it for that use.
2. *"Part winter detector."* My Stage 1 null model shows the same trap in miniature: a structure-free blob already produces a respectable silhouette, and my "heating-season" regime is partly a calendar. In Stage 4, the input PSI fires every winter. A model or monitor that has learned the season can look accurate while it understands nothing about the event.
3. *Autocorrelated errors.* GFT's errors this week predicted its errors next week. Mine do too, which is why the textbook PSI threshold fails and why my monitor needs thresholds calibrated on healthy data and two consecutive alarms.
4. *Algorithm dynamics.* For GFT, the data-generating system (search behaviour and Google's own changes) drifted. For me, sensors degrade, and even healthy station relationships shift by 5–13% between years. The answer is the same in both cases: monitor the *relationship* (residuals against independent measurements), keep a ground-truth channel, and have a rollback.

## 9. Stage 5b: essay, "My project in 2030"

By 2030, my gradient-boosting model with 17 hand-made features will look old-fashioned. **Foundation models** for weather and the atmosphere, trained on decades of reanalysis and satellite data, will be able to produce a PM2.5 field for every square kilometre of Beijing, or Almaty, without a single local sensor. This is exactly the GFT temptation in a stronger form. The 2030 version of my thesis becomes sharper: a foundation model trained mostly on well-instrumented regions will be most confident and least checked where there are no sensors. The blind spot will not disappear; it will become invisible. The most useful part of my project for 2030 is therefore not the model. It is the evaluation design: leave-one-station-out, the dose-response test, and disaggregated metrics with intervals. These should be applied to any foundation model before a city relies on it.

**Regulation** is moving the same way. Under the EU AI Act, systems used by public authorities in areas affecting health and safety face requirements for data governance, documentation, human oversight and post-market monitoring. A city alert system would need what this project builds in small form: a Model Card that names who could be harmed, documented trade-offs (my coverage-aware threshold), drift monitoring and a rollback plan. I expect regulators to ask the question this project asks, *"for whom does the model fail?"*, and not only *"how accurate is it on average?"*.

**Edge AI** changes the sensor side. Low-cost optical sensors with on-device models can calibrate themselves against humidity and detect their own drift. This could make the sparse-suburb problem cheaper to solve than to model. My drift simulation shows why this matters: a single degraded sensor triples its neighbours' error, and my central monitor needs five weeks to notice. A sensor that checks itself at the edge could flag the failure in days. In 2030 I would put the sensor-health monitor on the device and keep the cross-sensor residual check centrally as a second line.

**Explainability** will be expected by default, but it has to be the right kind. Explaining *which features* drove a prediction (for example, that the IDW reading dominates) does not help a resident of Huairou. What helps is an explanation of *how much to trust the number*: "your three nearest sensors are 31 km away, and estimates here are about 1.4 times less accurate." My API already returns this low-coverage warning. In 2030 I would replace it with calibrated prediction intervals, which grow automatically where the network is thin.

My project in 2030 is therefore less a better predictor than an **accountability layer**. It sits between powerful general models and local decisions, and it keeps asking where the data are missing and who pays for that.

## Use of AI tools

I used an AI assistant (Claude, Anthropic) to help with code structure, debugging and drafting text. All experiments were run from the repository, and I checked the results and can explain and reproduce each of them.

## References

Zhang, S. et al. (2017). Cautionary tales on air-quality improvement in Beijing. *Proc. R. Soc. A* 473: 20170457 (dataset: UCI #501). · Lazer, D., Kennedy, R., King, G., Vespignani, A. (2014). The Parable of Google Flu: Traps in Big Data Analysis. *Science* 343: 1203–1205. · Ginsberg, J. et al. (2009). Detecting influenza epidemics using search engine query data. *Nature* 457: 1012–1014. · Kingma & Welling (2014). Auto-Encoding Variational Bayes. · Higgins et al. (2017). β-VAE. · Gulrajani et al. (2017). Improved Training of Wasserstein GANs. · Chawla et al. (2002). SMOTE. · Hardt, Price, Srebro (2016). Equality of Opportunity in Supervised Learning. · Mitchell et al. (2019). Model Cards for Model Reporting.
