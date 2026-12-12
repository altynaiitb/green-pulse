"""Stage 2: conditional VAE and conditional WGAN-GP for station-day rows, plus checks.

Each generated row is a full training example for the alert model (weather + neighbour
summary + target PM2.5), conditioned on the alert level. That lets us ask the project
question directly: do synthetic *severe* episodes make the alert model better?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import linalg
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import NearestNeighbors
from torch import nn

from .features import FEATURES, TARGET

GEN_COLUMNS = FEATURES + [TARGET]
N_LEVELS = 4


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class Standardizer:
    def fit(self, X: np.ndarray) -> Standardizer:
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd

    def inverse(self, Z):
        return Z * self.sd + self.mu


GEOMETRY = ["nn_dist_km", "mean3_dist_km", "n_within_15km", "n_sensors"]


def postprocess(df: pd.DataFrame, geometry_bank: np.ndarray | None = None) -> pd.DataFrame:
    """Push generated rows back onto the valid domain of each feature.

    The network geometry (distances / sensor counts) can only take the values of real
    sensor configurations, so each synthetic row is snapped to the nearest real
    configuration in `geometry_bank` (unique rows of GEOMETRY in the training data).
    Months are snapped to the 12 calendar months.
    """
    df = df.copy()
    df["heating"] = df["heating"].clip(0, 1).round()
    month = np.round(np.arctan2(df["month_sin"], df["month_cos"]) / (2 * np.pi) * 12) % 12
    month = month.replace(0, 12)
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    for c in ["log_rain", "wspm", "dew_depr", "nb_log_pm25_sd"]:
        df[c] = df[c].clip(lower=0)
    if geometry_bank is not None:
        scale = geometry_bank.std(0) + 1e-6
        g = df[GEOMETRY].to_numpy() / scale
        nn_ = NearestNeighbors(n_neighbors=1).fit(geometry_bank / scale)
        df[GEOMETRY] = geometry_bank[nn_.kneighbors(g)[1][:, 0]]
    else:
        for c in ["n_within_15km", "n_sensors"]:
            df[c] = df[c].round().clip(0, 11)
        df["n_sensors"] = df["n_sensors"].clip(lower=1)
        df["nn_dist_km"] = df["nn_dist_km"].clip(lower=0.5)
        df["mean3_dist_km"] = np.maximum(df["mean3_dist_km"], df["nn_dist_km"])
    df[TARGET] = df[TARGET].clip(lower=np.log1p(1.0))
    return df


def geometry_bank(rows: pd.DataFrame) -> np.ndarray:
    return rows[GEOMETRY].drop_duplicates().to_numpy()


def _onehot(levels: np.ndarray) -> torch.Tensor:
    return torch.nn.functional.one_hot(torch.as_tensor(levels, dtype=torch.long), N_LEVELS).float()


def _sampler_weights(levels: np.ndarray, power: float = 0.5) -> np.ndarray:
    """Partial class balancing: p(row) ~ freq(level)^-power. power=0.5 lets rare levels
    be seen more often without replaying the same few hundred severe rows endlessly."""
    freq = np.bincount(levels, minlength=N_LEVELS) / len(levels)
    w = freq[levels] ** -power
    return w / w.sum()


# --------------------------------------------------------------------------- CVAE
class CVAE(nn.Module):
    def __init__(self, d: int, z_dim: int = 6, h: int = 128):
        super().__init__()
        self.z_dim = z_dim
        self.enc = nn.Sequential(nn.Linear(d + N_LEVELS, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.mu = nn.Linear(h, z_dim)
        self.logvar = nn.Linear(h, z_dim)
        self.dec = nn.Sequential(nn.Linear(z_dim + N_LEVELS, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, d))

    def encode(self, x, c):
        hidden = self.enc(torch.cat([x, c], 1))
        return self.mu(hidden), self.logvar(hidden)

    def decode(self, z, c):
        return self.dec(torch.cat([z, c], 1))

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, c), mu, logvar


def train_cvae(Xs: np.ndarray, levels: np.ndarray, beta: float = 1.0, z_dim: int = 6,
               epochs: int = 80, batch: int = 256, lr: float = 2e-3, seed: int = 0):
    """Returns (model, history). Loss = per-row squared error (summed over features) + beta*KL."""
    set_seed(seed)
    X = torch.as_tensor(Xs, dtype=torch.float32)
    C = _onehot(levels)
    model = CVAE(X.shape[1], z_dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    p = torch.as_tensor(_sampler_weights(levels))
    steps = len(X) // batch
    hist = []
    for _ in range(epochs):
        rec_sum = kl_sum = 0.0
        for _ in range(steps):
            idx = torch.multinomial(p, batch, replacement=True)
            xb, cb = X[idx], C[idx]
            xr, mu, logvar = model(xb, cb)
            rec = ((xr - xb) ** 2).sum(1).mean()
            kl = (-0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(1)).mean()
            loss = rec + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            rec_sum += rec.item()
            kl_sum += kl.item()
        hist.append({"recon": rec_sum / steps, "kl": kl_sum / steps})
    model.eval()
    return model, pd.DataFrame(hist)


@torch.no_grad()
def cvae_sample(model: CVAE, level: int, n: int, seed: int = 0) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, model.z_dim, generator=g)
    return model.decode(z, _onehot(np.full(n, level))).numpy()


@torch.no_grad()
def cvae_encode(model: CVAE, Xs: np.ndarray, levels: np.ndarray) -> np.ndarray:
    mu, _ = model.encode(torch.as_tensor(Xs, dtype=torch.float32), _onehot(levels))
    return mu.numpy()


@torch.no_grad()
def cvae_active_units(model: CVAE, Xs: np.ndarray, levels: np.ndarray, thr: float = 0.01) -> int:
    """Latent dimensions whose posterior mean varies across data (Burda et al. 2016)."""
    return int((cvae_encode(model, Xs, levels).var(0) > thr).sum())


@torch.no_grad()
def cvae_interpolate(model: CVAE, xa, ca: int, xb, cb: int, steps: int = 9) -> np.ndarray:
    """Linear path between two encoded rows; the condition is interpolated too (soft one-hot)."""
    za = cvae_encode(model, xa[None], np.array([ca]))[0]
    zb = cvae_encode(model, xb[None], np.array([cb]))[0]
    t = np.linspace(0, 1, steps)[:, None]
    z = torch.as_tensor((1 - t) * za + t * zb, dtype=torch.float32)
    c = (1 - torch.as_tensor(t, dtype=torch.float32)) * _onehot(np.array([ca])) + \
        torch.as_tensor(t, dtype=torch.float32) * _onehot(np.array([cb]))
    return model.decode(z, c).numpy()


# --------------------------------------------------------------------------- WGAN-GP
class Generator(nn.Module):
    def __init__(self, d: int, noise: int = 16, h: int = 128):
        super().__init__()
        self.noise = noise
        self.net = nn.Sequential(nn.Linear(noise + N_LEVELS, h), nn.LeakyReLU(0.2),
                                 nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, d))

    def forward(self, z, c):
        return self.net(torch.cat([z, c], 1))


class Critic(nn.Module):
    def __init__(self, d: int, h: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + N_LEVELS, h), nn.LeakyReLU(0.2),
                                 nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, 1))

    def forward(self, x, c):
        return self.net(torch.cat([x, c], 1))


def train_wgan_gp(Xs: np.ndarray, levels: np.ndarray, iters: int = 2000, n_critic: int = 5,
                  batch: int = 256, lr: float = 2e-4, gp_weight: float = 10.0, seed: int = 0):
    """Conditional WGAN-GP (Gulrajani et al. 2017). Returns (generator, history)."""
    set_seed(seed)
    X = torch.as_tensor(Xs, dtype=torch.float32)
    C = _onehot(levels)
    d = X.shape[1]
    G, D = Generator(d), Critic(d)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.9))
    p = torch.as_tensor(_sampler_weights(levels))
    hist = []
    for it in range(iters):
        for _ in range(n_critic):
            idx = torch.multinomial(p, batch, replacement=True)
            xr, cr = X[idx], C[idx]
            xf = G(torch.randn(batch, G.noise), cr).detach()
            eps = torch.rand(batch, 1)
            xi = (eps * xr + (1 - eps) * xf).requires_grad_(True)
            grad = torch.autograd.grad(D(xi, cr).sum(), xi, create_graph=True)[0]
            gp = ((grad.norm(2, dim=1) - 1) ** 2).mean()
            w_dist = D(xr, cr).mean() - D(xf, cr).mean()
            loss_d = -w_dist + gp_weight * gp
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()
        idx = torch.multinomial(p, batch, replacement=True)
        loss_g = -D(G(torch.randn(batch, G.noise), C[idx]), C[idx]).mean()
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
        if it % 50 == 0:
            hist.append({"iter": it, "wasserstein": w_dist.item(), "gp": gp.item()})
    G.eval()
    return G, pd.DataFrame(hist)


@torch.no_grad()
def gan_sample(G: Generator, level: int, n: int, seed: int = 0) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    return G(torch.randn(n, G.noise, generator=g), _onehot(np.full(n, level))).numpy()


# --------------------------------------------------------------------------- checks
def frechet_distance(real: np.ndarray, gen: np.ndarray) -> float:
    """Frechet distance between Gaussian fits (the FID formula, on standardized tabular rows)."""
    mu1, mu2 = real.mean(0), gen.mean(0)
    s1, s2 = np.cov(real, rowvar=False), np.cov(gen, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    covmean = covmean.real if np.iscomplexobj(covmean) else covmean
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def c2st_auc(real: np.ndarray, gen: np.ndarray, seed: int = 0) -> float:
    """Classifier two-sample test: ROC-AUC of telling real from synthetic. 0.5 = indistinguishable."""
    n = min(len(real), len(gen))
    rng = np.random.default_rng(seed)
    a = real[rng.choice(len(real), n, replace=False)]
    b = gen[rng.choice(len(gen), n, replace=False)]
    X = np.vstack([a, b])
    y = np.r_[np.zeros(n), np.ones(n)]
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed)
    return float(cross_val_score(clf, X, y, cv=3, scoring="roc_auc").mean())


def mode_coverage(real: np.ndarray, gen: np.ndarray, k: int = 20, seed: int = 0) -> dict:
    """Concrete mode-collapse test.

    Fit k-means with k modes on REAL rows. A mode counts as covered when it receives at
    least 20% of its real share of synthetic rows. A collapsed generator covers few modes;
    the diversity ratio (mean pairwise distance synthetic / real) falls far below 1.
    """
    km = KMeans(k, n_init=5, random_state=seed).fit(real)
    pr = np.bincount(km.labels_, minlength=k) / len(real)
    pg = np.bincount(km.predict(gen), minlength=k) / len(gen)
    covered = int((pg >= 0.2 * pr).sum())
    m = 0.5 * (pr + pg)
    js = 0.5 * np.sum(pr * np.log((pr + 1e-12) / (m + 1e-12))) + 0.5 * np.sum(pg * np.log((pg + 1e-12) / (m + 1e-12)))
    rng = np.random.default_rng(seed)

    def mpd(A):
        A = A[rng.choice(len(A), min(800, len(A)), replace=False)]
        diff = A[:, None, :] - A[None, :, :]
        return np.sqrt((diff**2).sum(-1)).mean()

    return {"modes_covered": covered, "k": k, "js_divergence": float(js),
            "diversity_ratio": float(mpd(gen) / mpd(real))}


def dcr(reference: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Distance to closest record: for each query row, distance to its nearest reference row."""
    nn_ = NearestNeighbors(n_neighbors=1).fit(reference)
    return nn_.kneighbors(query)[0][:, 0]


def smote(X: np.ndarray, n: int, k: int = 5, seed: int = 0) -> np.ndarray:
    """Plain SMOTE (Chawla et al. 2002) on standardized rows, including the target column."""
    rng = np.random.default_rng(seed)
    nn_ = NearestNeighbors(n_neighbors=k + 1).fit(X)
    neigh = nn_.kneighbors(X)[1][:, 1:]
    i = rng.integers(0, len(X), n)
    j = neigh[i, rng.integers(0, k, n)]
    lam = rng.random((n, 1))
    return X[i] + lam * (X[j] - X[i])
