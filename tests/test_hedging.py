"""Hedge ratio estimation."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from crackmon import hedging as H  # noqa: E402


def _data(n=300, beta=0.8, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 2, n)
    y = beta * x + rng.normal(0, 1, n)
    idx = pd.date_range("2010-01-01", periods=n, freq="W-FRI")
    return pd.Series(y, idx), pd.DataFrame({"f": x}, idx)


def test_rolling_ols_recovers_beta_and_has_no_lookahead():
    y, X = _data()
    h = H.rolling_ols(y, X, window=104)["f"]
    assert h.iloc[:104].isna().all()                 # nothing before a full window
    assert abs(h.dropna().mean() - 0.8) < 0.05
    y2 = y.copy()
    y2.iloc[200] += 1000                              # a shock in week 200 ...
    h2 = H.rolling_ols(y2, X, window=104)["f"]
    assert h2.iloc[:201].equals(h.iloc[:201])         # ... cannot change ratios up to week 200


def test_huber_resists_an_outlier_week():
    y, X = _data()
    y.iloc[150] += 60                                 # one hurricane week
    X.iloc[150] += 25
    ols = H.rolling_ols(y, X, window=104)["f"].iloc[151:254].mean()
    rob = H.rolling_ols(y, X, window=104, robust=True)["f"].iloc[151:254].mean()
    assert abs(rob - 0.8) < abs(ols - 0.8) / 4      # much less pulled (Huber limits outliers in y, not leverage in x)


def test_effectiveness():
    u = pd.Series([1.0, -1.0, 2.0, -2.0])
    assert H.hedge_effectiveness(u, u * 0.5) == 0.75
    assert H.hedge_effectiveness(u, u) == 0.0


def test_gulf_coast_321_identity():
    spot = pd.DataFrame({"Gas_GC": [2.0], "ULSD_GC": [2.5], "WTI_spot": [70.0]})
    m = H.gulf_coast_margins(spot).iloc[0]
    assert np.isclose(m.GC_321, 2 / 3 * m.GC_Gasoline + 1 / 3 * m.GC_Distillate)
