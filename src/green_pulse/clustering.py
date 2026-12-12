"""Stage 1: pollution regimes via clustering, model selection, stability and a null model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


def fit_labels(X: np.ndarray, k: int, method: str, seed: int = 0) -> np.ndarray:
    if method == "kmeans":
        return KMeans(k, n_init=10, random_state=seed).fit_predict(X)
    if method == "gmm":
        return GaussianMixture(k, covariance_type="full", n_init=3, random_state=seed).fit(X).predict(X)
    if method == "ward":
        return AgglomerativeClustering(k, linkage="ward").fit_predict(X)
    raise ValueError(method)


def selection_table(X: np.ndarray, ks=range(2, 9), seed: int = 0) -> pd.DataFrame:
    """Silhouette (higher better), Calinski-Harabasz (higher), Davies-Bouldin (lower), GMM BIC (lower)."""
    rows = []
    for k in ks:
        for method in ["kmeans", "gmm", "ward"]:
            lab = fit_labels(X, k, method, seed)
            row = {
                "k": k, "method": method,
                "silhouette": silhouette_score(X, lab),
                "calinski_harabasz": calinski_harabasz_score(X, lab),
                "davies_bouldin": davies_bouldin_score(X, lab),
            }
            if method == "gmm":
                row["bic"] = GaussianMixture(k, covariance_type="full", n_init=3,
                                             random_state=seed).fit(X).bic(X)
            rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_stability(X: np.ndarray, k: int, method: str, n_boot: int = 20, seed: int = 0) -> np.ndarray:
    """ARI between the full-data clustering and a clustering fitted on a bootstrap sample,
    compared on the points that were drawn. 1 = perfectly stable, ~0 = random."""
    rng = np.random.default_rng(seed)
    ref = fit_labels(X, k, method, seed)
    aris = []
    for b in range(n_boot):
        idx = rng.choice(len(X), size=len(X), replace=True)
        uniq = np.unique(idx)
        lab = fit_labels(X[uniq], k, method, seed + b + 1)
        aris.append(adjusted_rand_score(ref[uniq], lab))
    return np.array(aris)


def null_like(X: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Data with no cluster structure but realistic marginals/covariance.

    gaussian : one multivariate normal with the same mean and covariance (a single blob)
    permute  : each column shuffled independently (same marginals, no joint structure)
    """
    if kind == "gaussian":
        return rng.multivariate_normal(X.mean(0), np.cov(X, rowvar=False), size=len(X))
    if kind == "permute":
        return np.column_stack([rng.permutation(col) for col in X.T])
    raise ValueError(kind)


def null_experiment(X: np.ndarray, k: int, method: str = "kmeans", n_rep: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for kind in ["gaussian", "permute"]:
        for r in range(n_rep):
            Xn = StandardScaler().fit_transform(null_like(X, kind, rng))
            lab = fit_labels(Xn, k, method, seed + r)
            rows.append({"null": kind, "rep": r, "silhouette": silhouette_score(Xn, lab),
                         "calinski_harabasz": calinski_harabasz_score(Xn, lab)})
    return pd.DataFrame(rows)


def name_regimes(profile: pd.DataFrame) -> dict[int, str]:
    """Give each cluster a plain-language name from its standardized profile (z-scores).

    The rules come from atmospheric chemistry and are applied greedily, one cluster each:
    1. clean / ventilated            low PM, strong wind, dry air
    2. heating-season stagnant       high SO2 + CO (coal/biomass heating), cold air;
                                     these days are also the inversion episodes
    3. warm-season photochemical     high O3 and temperature
    4. humid / rain washout          rain and humid air
    Any further cluster is 'transitional' and described by its two strongest z-scores.
    The names are hypotheses: the notebook checks them against month and weather tables.
    """
    names: dict[int, str] = {}
    z = profile
    left = list(z.index)
    rules = [
        (-z["log_pm25"] + z["wspm"] + z["dew_depr"], "clean / ventilated"),
        (z["log_so2"] + z["log_co"] - z["temp"], "heating-season stagnant (inversion)"),
        (z["log_o3"] + z["temp"], "warm-season photochemical"),
        (z["log_rain"] - z["dew_depr"], "humid / rain washout"),
    ]
    for score, label in rules:
        if not left:
            break
        c = score.loc[left].idxmax()
        names[c] = label
        left.remove(c)
    for c in left:
        top = z.loc[c].abs().sort_values(ascending=False).index[:2]
        desc = ", ".join(f"{'high' if z.loc[c, t] > 0 else 'low'} {t}" for t in top)
        names[c] = f"transitional ({desc})"
    return {int(k): v for k, v in names.items()}
