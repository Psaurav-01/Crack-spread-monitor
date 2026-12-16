"""
Hedging a physical refining margin with NYMEX crack spread futures.

Exposure: a Gulf Coast refinery's physical 3:2:1 margin, priced from EIA spot prices
    GC 3:2:1 = [2 x Gulf Coast gasoline + 1 x Gulf Coast ULSD] x 42 - 3 x WTI Cushing, / 3   ($/bbl)
Hedge instruments: NYMEX futures cracks (NY Harbor RBOB and ULSD vs WTI), front month,
roll days dropped (see data.py).

Everything is measured on weekly changes (Friday to Friday), the usual horizon for hedge
ratio work: daily spot and futures prints are not taken at exactly the same time, and that
timing noise would bias daily hedge ratios towards zero.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GAL = 42


def gulf_coast_margins(spot: pd.DataFrame) -> pd.DataFrame:
    """Physical crack spreads in $/bbl from EIA spot prices."""
    g, d, c = spot["Gas_GC"] * GAL, spot["ULSD_GC"] * GAL, spot["WTI_spot"]
    return pd.DataFrame({"GC_321": (2 * g + d - 3 * c) / 3,
                         "GC_Gasoline": g - c,
                         "GC_Distillate": d - c})


def weekly_level_change(levels: pd.DataFrame) -> pd.DataFrame:
    """Friday-to-Friday change of a level series (no rolls in spot prices)."""
    return levels.resample("W-FRI").last().diff().iloc[1:]


def weekly_sum(daily_changes: pd.DataFrame) -> pd.DataFrame:
    """Weekly sum of daily changes (NaN = dropped roll day, counted as 0)."""
    return daily_changes.resample("W-FRI").sum(min_count=1)


def _huber_fit(A: np.ndarray, y: np.ndarray, k: float = 1.345, iters: int = 50) -> np.ndarray:
    """Huber M-estimator by iteratively reweighted least squares. Residuals beyond k robust
    standard deviations (MAD-based) get weight k/|r| instead of 1, so a few extreme weeks
    (e.g. a hurricane) cannot dominate the hedge ratio."""
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    for _ in range(iters):
        r = y - A @ beta
        scale = 1.4826 * np.median(np.abs(r - np.median(r))) or 1e-12
        u = np.abs(r) / scale
        w = np.where(u <= k, 1.0, k / u)
        sw = np.sqrt(w)
        new = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        if np.allclose(new, beta, atol=1e-8):
            break
        beta = new
    return beta


def rolling_ols(y: pd.Series, X: pd.DataFrame, window: int = 104, robust: bool = False) -> pd.DataFrame:
    """Hedge ratios for week t estimated on the `window` weeks BEFORE t (no look-ahead).
    Regression of y on X with an intercept (OLS, or Huber if robust=True); returns the slopes."""
    out = pd.DataFrame(np.nan, index=y.index, columns=X.columns)
    Y, Xv = y.to_numpy(), X.to_numpy()
    for t in range(window, len(y)):
        yy, xx = Y[t - window:t], Xv[t - window:t]
        ok = ~np.isnan(yy) & ~np.isnan(xx).any(axis=1)
        if ok.sum() < window // 2:
            continue
        A = np.column_stack([np.ones(ok.sum()), xx[ok]])
        beta = _huber_fit(A, yy[ok]) if robust else np.linalg.lstsq(A, yy[ok], rcond=None)[0]
        out.iloc[t] = beta[1:]
    return out


def hedge_effectiveness(unhedged: pd.Series, hedged: pd.Series) -> float:
    """Share of the variance removed by the hedge: 1 - Var(hedged) / Var(unhedged)."""
    both = pd.concat([unhedged, hedged], axis=1).dropna()
    return float(1 - both.iloc[:, 1].var() / both.iloc[:, 0].var())
