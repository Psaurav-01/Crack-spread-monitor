"""VaR and ES backtests. Adapted from Project 3 (src/varbt/backtest.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def breaches(loss: pd.Series, var: pd.Series) -> pd.Series:
    """1 on days the realised loss exceeded the VaR forecast."""
    return (loss > var).astype(int)


def kupiec_pof(hits: np.ndarray, p: float) -> tuple[float, float]:
    """Kupiec (1995) proportion-of-failures LR test. H0: breach rate = p.
    Returns (LR, p-value), LR ~ chi2(1)."""
    hits = np.asarray(hits)
    n, x = len(hits), hits.sum()
    phat = x / n
    def ll(q):
        return (n - x) * np.log1p(-q) + (x * np.log(q) if x > 0 else 0.0)
    lr = -2 * (ll(p) - (ll(phat) if 0 < x < n else (0.0 if x == 0 else -np.inf)))
    return lr, 1 - stats.chi2.cdf(lr, 1)


def christoffersen(hits: np.ndarray, p: float) -> dict:
    """Christoffersen (1998): independence (does a breach today make one
    tomorrow more likely?) and conditional coverage = Kupiec + independence."""
    h = np.asarray(hits).astype(int)
    a, b = h[:-1], h[1:]
    n00 = np.sum((a == 0) & (b == 0)); n01 = np.sum((a == 0) & (b == 1))
    n10 = np.sum((a == 1) & (b == 0)); n11 = np.sum((a == 1) & (b == 1))
    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    def xlogy(x, y):
        return x * np.log(y) if x > 0 else 0.0
    l0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    l1 = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    lr_ind = -2 * (l0 - l1)
    lr_uc, _ = kupiec_pof(h, p)
    lr_cc = lr_uc + lr_ind
    return {"n11": int(n11), "pi01": pi01, "pi11": pi11,
            "LR_ind": lr_ind, "p_ind": 1 - stats.chi2.cdf(lr_ind, 1),
            "LR_cc": lr_cc, "p_cc": 1 - stats.chi2.cdf(lr_cc, 2)}


def traffic_light(hits: pd.Series, window: int = 250) -> pd.DataFrame:
    """Basel traffic light on rolling 250-day breach counts at 99%:
    green 0-4, yellow 5-9, red 10+."""
    cnt = hits.rolling(window).sum().dropna()
    zone = pd.cut(cnt, [-1, 4, 9, np.inf], labels=["green", "yellow", "red"])
    return pd.DataFrame({"count": cnt, "zone": zone})


def acerbi_szekely_z2(loss, var, es, a: float = 0.975) -> float:
    """Acerbi & Szekely (2014) Z2 test statistic, in loss terms.
    Z2 = 1 - sum(L_t * 1{L_t > VaR_t} / ES_t) / (T (1-a)).
    E[Z2] = 0 if ES (and VaR) are right; Z2 < 0 means ES is too small."""
    loss, var, es = map(np.asarray, (loss, var, es))
    T = len(loss)
    return 1 - np.sum(loss * (loss > var) / es) / (T * (1 - a))


def z2_pvalue(forecast, loss, n_sims: int = 2000, seed: int = 0, a: float = 0.975):
    """One-sided p-value of Z2 by simulating losses from each day's predicted
    distribution (the model is assumed correct under H0)."""
    rng = np.random.default_rng(seed)
    tab = forecast.table
    var, es = tab["VaR975"].to_numpy(), tab["ES975"].to_numpy()
    T = len(tab)
    acc = np.zeros(n_sims)
    for i in range(T):
        u = rng.random(n_sims)
        Ls = forecast.loss_quantile(i, u)
        acc += Ls * (Ls > var[i]) / es[i]
    z_sim = 1 - acc / (T * (1 - a))
    z_obs = acerbi_szekely_z2(loss, var, es, a)
    return z_obs, float(np.mean(z_sim <= z_obs)), z_sim


def quantile_loss(loss, var, a):
    """Tick (pinball) loss of a VaR forecast; lower is better."""
    loss, var = np.asarray(loss), np.asarray(var)
    return np.mean((a - (loss <= var)) * (loss - var))


def fz0_loss(loss, var, es, a: float = 0.975):
    """FZ0 joint VaR/ES scoring function (Patton, Ziegel & Chen 2019), written
    for losses. Lower average = better VaR+ES forecasts. Needs ES > 0."""
    loss, var, es = map(np.asarray, (loss, var, es))
    hit = (loss > var).astype(float)
    return np.mean(hit * (loss - var) / ((1 - a) * es) + var / es + np.log(es) - 1)
