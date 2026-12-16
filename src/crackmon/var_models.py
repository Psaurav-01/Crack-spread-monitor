"""VaR / ES forecasting models.

Adapted from my VaR/ES backtesting project (Project 3, src/varbt/models.py).
Here the input is a daily P&L in $/bbl (change in the crack spread), not a % return,
because a spread can be near zero or negative and has no meaningful % return.

Conventions
* Loss L_t = -P&L_t (positive = loss), in $/bbl.
* VaR_a is the a-quantile of the loss distribution, ES_a the mean loss beyond VaR_a.
  a = 0.99 for VaR (Basel), a = 0.975 for ES (FRTB).
* A forecast for day t uses data up to and including day t-1 only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy import optimize, signal, stats

LEVELS = {"VaR99": 0.99, "VaR975": 0.975}
ES_LEVEL = 0.975


@dataclass
class Forecast:
    name: str
    table: pd.DataFrame                       # VaR99, VaR975, ES975 (losses, > 0)
    loss_quantile: Callable[[int, np.ndarray], np.ndarray]  # (day i, u) -> loss quantiles


# ---------------------------------------------------------------- helpers
def empirical_var_es(losses: np.ndarray, a: float) -> tuple[float, float]:
    """VaR = a-quantile of losses; ES = mean of the losses at or above VaR."""
    var = np.quantile(losses, a)
    es = losses[losses >= var].mean()
    return var, es


def normal_var_es(mu: float, sigma: float, a: float) -> tuple[float, float]:
    """For loss L ~ N(mu, sigma^2)."""
    z = stats.norm.ppf(a)
    return mu + sigma * z, mu + sigma * stats.norm.pdf(z) / (1 - a)


def t_var_es(mu: float, scale: float, nu: float, a: float) -> tuple[float, float]:
    """For loss L = mu + scale * T, T ~ Student-t(nu) (not unit variance)."""
    q = stats.t.ppf(a, nu)
    es_std = stats.t.pdf(q, nu) / (1 - a) * (nu + q * q) / (nu - 1)
    return mu + scale * q, mu + scale * es_std


def _table(index, rows) -> pd.DataFrame:
    return pd.DataFrame(rows, index=index, columns=["VaR99", "VaR975", "ES975"])


# ---------------------------------------------------------------- stage 2
def historical_simulation(r: pd.Series, window: int = 500) -> Forecast:
    loss = -r.to_numpy()
    idx = r.index[window:]
    rows, samples = [], []
    for i in range(window, len(r)):
        w = np.sort(loss[i - window:i])
        samples.append(w)
        rows.append([empirical_var_es(w, 0.99)[0], *empirical_var_es(w, 0.975)])
    tab = _table(idx, rows)
    return Forecast("Historical sim", tab, lambda i, u: np.quantile(samples[i], u))


def normal_model(r: pd.Series, window: int = 500) -> Forecast:
    loss = -r.to_numpy()
    idx = r.index[window:]
    mus, sds = [], []
    for i in range(window, len(r)):
        w = loss[i - window:i]
        mus.append(w.mean()); sds.append(w.std(ddof=1))
    mus, sds = np.array(mus), np.array(sds)
    rows = [[normal_var_es(m, s, 0.99)[0], *normal_var_es(m, s, 0.975)] for m, s in zip(mus, sds)]
    return Forecast("Normal", _table(idx, rows),
                    lambda i, u: mus[i] + sds[i] * stats.norm.ppf(u))


def student_t_model(r: pd.Series, window: int = 500, refit_every: int = 20) -> Forecast:
    """Location-scale Student-t fitted by maximum likelihood on the window.
    The fit (mu, scale, nu) is refreshed every `refit_every` days to save time."""
    loss = -r.to_numpy()
    idx = r.index[window:]
    params, rows = [], []
    p = None
    for k, i in enumerate(range(window, len(r))):
        if k % refit_every == 0:
            nu, mu, sc = stats.t.fit(loss[i - window:i])
            nu = max(nu, 2.05)  # ES needs nu > 1; variance needs nu > 2
            p = (mu, sc, nu)
        params.append(p)
        rows.append([t_var_es(*p, 0.99)[0], *t_var_es(*p, 0.975)])
    params = np.array(params)
    tab = _table(idx, rows)
    tab["nu"] = params[:, 2]
    return Forecast("Student-t", tab,
                    lambda i, u: params[i, 0] + params[i, 1] * stats.t.ppf(u, params[i, 2]))


# ---------------------------------------------------------------- stage 3
def ewma_model(r: pd.Series, lam: float = 0.94, window: int = 500) -> Forecast:
    """RiskMetrics: zero mean, sigma^2_t = lam sigma^2_{t-1} + (1-lam) r^2_{t-1}, normal."""
    x = r.to_numpy()
    var = np.empty(len(x))
    var[0] = x[:window].var()  # start value; burn-in covers its effect
    for t in range(1, len(x)):
        var[t] = lam * var[t - 1] + (1 - lam) * x[t - 1] ** 2
    sd = np.sqrt(var[window:])
    rows = [[normal_var_es(0.0, s, 0.99)[0], *normal_var_es(0.0, s, 0.975)] for s in sd]
    tab = _table(r.index[window:], rows)
    tab["sigma"] = sd
    return Forecast("EWMA (0.94)", tab, lambda i, u: sd[i] * stats.norm.ppf(u))


def _std_t_logpdf(z, nu):
    """Log density of a Student-t rescaled to unit variance."""
    s = np.sqrt((nu - 2) / nu)
    return stats.t.logpdf(z / s, nu) - np.log(s)


def garch_filter(x: np.ndarray, mu, omega, alpha, beta) -> np.ndarray:
    """Conditional variances sigma^2_t for t = 0..len(x) (one extra: the forecast).
    sigma^2_{t+1} = omega + alpha e_t^2 + beta sigma^2_t, started at the sample
    variance. Run as a linear filter (fast) instead of a Python loop."""
    e2 = (x - mu) ** 2
    v0 = e2.mean()
    rest = signal.lfilter([1.0], [1.0, -beta], omega + alpha * e2, zi=[beta * v0])[0]
    return np.r_[v0, rest]


def fit_garch_t(x: np.ndarray, start=None) -> np.ndarray:
    """MLE of GARCH(1,1) with unit-variance Student-t errors.
    Returns (mu, omega, alpha, beta, nu). Inputs of order 1 ($/bbl changes) keep the optimiser well scaled."""
    def nll(p):
        mu, om, a, b, nu = p
        if om <= 0 or a < 0 or b < 0 or a + b >= 0.999 or nu <= 2.1 or nu > 200:
            return 1e10
        v = garch_filter(x, mu, om, a, b)[:-1]
        z = (x - mu) / np.sqrt(v)
        return -np.sum(_std_t_logpdf(z, nu) - 0.5 * np.log(v))
    x0 = start if start is not None else np.array([x.mean(), 0.05 * x.var(), 0.08, 0.9, 8.0])
    res = optimize.minimize(nll, x0, method="Nelder-Mead",
                            options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
    return res.x


def garch_models(r: pd.Series, window: int = 500, fit_window: int = 1000,
                 refit_every: int = 20):
    """GARCH(1,1)-t and filtered historical simulation (FHS) from the same fits.

    Parameters are re-estimated every `refit_every` days on the last
    `fit_window` days of returns (fewer at the start). The variance is updated
    every day. FHS = GARCH sigma forecast x empirical quantiles of the
    standardised residuals of the last `fit_window` days (no t assumption)."""
    x = r.to_numpy()
    n = len(x)
    out_g, out_f, gq, fz, pars = [], [], [], [], []
    p = None
    for k, i in enumerate(range(window, n)):
        lo = max(0, i - fit_window)
        if k % refit_every == 0:
            p = fit_garch_t(x[lo:i], start=p)
        mu, om, a, b, nu = p
        v = garch_filter(x[lo:i], mu, om, a, b)
        sig = np.sqrt(v[-1])
        z = (x[lo:i] - mu) / np.sqrt(v[:-1])
        zl = np.sort(-z)  # standardised losses
        s = np.sqrt((nu - 2) / nu)
        # GARCH-t: loss = -mu + sig * s * T(nu)
        var99 = -mu + sig * s * stats.t.ppf(0.99, nu)
        var975, es975 = t_var_es(-mu, sig * s, nu, 0.975)
        out_g.append([var99, var975, es975])
        # FHS
        fv99 = -mu + sig * np.quantile(zl, 0.99)
        q975, e975 = empirical_var_es(zl, 0.975)
        out_f.append([fv99, -mu + sig * q975, -mu + sig * e975])
        gq.append((mu, sig * s, nu)); fz.append((mu, sig, zl)); pars.append([*p, sig])
    idx = r.index[window:]
    gt = _table(idx, out_g)
    pars = np.array(pars)
    for j, c in enumerate(["mu", "omega", "alpha", "beta", "nu", "sigma"]):
        gt[c] = pars[:, j]
    g = Forecast("GARCH(1,1)-t", gt,
                 lambda i, u: -gq[i][0] + gq[i][1] * stats.t.ppf(u, gq[i][2]))
    f = Forecast("Filtered HS", _table(idx, out_f),
                 lambda i, u: -fz[i][0] + fz[i][1] * np.quantile(fz[i][2], u))
    return g, f


# ---------------------------------------------------------------- live use
def fhs_latest(pnl, fit_window: int = 1000) -> dict:
    """Filtered-HS 1-day VaR/ES for tomorrow from the last `fit_window` P&L values.
    Returns losses (> 0) for a long and a short position:
    {"long": {"VaR95", "VaR99", "ES975"}, "short": {...}, "sigma": ..., "params": [...]}."""
    x = np.asarray(pnl, dtype=float)[-fit_window:]
    mu, om, a, b, nu = p = fit_garch_t(x)
    v = garch_filter(x, mu, om, a, b)
    sig = float(np.sqrt(v[-1]))
    z = (x - mu) / np.sqrt(v[:-1])
    out = {"sigma": sig, "params": [float(t) for t in p]}
    for side, zl, m in (("long", -z, -mu), ("short", z, mu)):
        q975, e975 = empirical_var_es(np.sort(zl), 0.975)
        out[side] = {"VaR95": float(m + sig * np.quantile(zl, 0.95)),
                     "VaR99": float(m + sig * np.quantile(zl, 0.99)),
                     "ES975": float(m + sig * e975)}
    return out
