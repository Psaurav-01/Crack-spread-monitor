"""Offline tests for scripts/build_data.py (no network: prices are synthetic)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build_data as bd  # noqa: E402

TODAY = pd.Timestamp("2026-12-16")


def synthetic_prices(n=400, seed=0, end=TODAY - pd.Timedelta(days=1)):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end, periods=n)
    wti = 70 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    rbob = 2.2 * np.exp(np.cumsum(rng.normal(0, 0.017, n)))
    ho = 2.5 * np.exp(np.cumsum(rng.normal(0, 0.016, n)))
    return pd.DataFrame({"WTI": wti, "RBOB": rbob, "HO": ho}, index=idx)


def test_clean_data_passes():
    bd.validate_prices(synthetic_prices(), today=TODAY)


@pytest.mark.parametrize("mutate, msg", [
    (lambda p: p.iloc[:100], "rows"),
    (lambda p: p.assign(WTI=p["WTI"].where(p.index != p.index[200], np.nan)), "NaN"),
    (lambda p: p.assign(WTI=p["WTI"].where(p.index != p.index[-5], -37.63)), "outside"),
    (lambda p: p.assign(RBOB=p["RBOB"].where(p.index != p.index[-10], p["RBOB"].iloc[-11] * 2)), "bad print"),
])
def test_bad_data_is_rejected(mutate, msg):
    with pytest.raises(bd.DataQualityError, match=msg):
        bd.validate_prices(mutate(synthetic_prices()), today=TODAY)


def test_old_extremes_are_allowed():
    """Genuine history (e.g. WTI at -$37.63 in April 2020) must not block the refresh."""
    p = synthetic_prices()
    p.iloc[50, 0] = -37.63
    bd.validate_prices(p, today=TODAY)


def test_stale_data_is_rejected():
    p = synthetic_prices(end=TODAY - pd.Timedelta(days=20))
    with pytest.raises(bd.DataQualityError, match="days old"):
        bd.validate_prices(p, today=TODAY)


def test_321_is_two_thirds_gasoline_plus_one_third_distillate():
    df = bd.compute_spreads(synthetic_prices())
    blend = 2 / 3 * df["Crack_Gasoline"] + 1 / 3 * df["Crack_Distillate"]
    np.testing.assert_allclose(df["Crack_321"], blend, atol=1e-10)


def test_var_es_sign_and_order():
    x = np.arange(-50, 50, dtype=float)          # 100 equally likely P&L outcomes
    var, es = bd.hist_var_es(x, 0.05)
    assert var == pytest.approx(-np.quantile(x, 0.05))
    assert var > 0 and es >= var              # ES is never smaller than VaR


def test_metrics_signs_are_consistent():
    p = synthetic_prices()
    df = bd.compute_spreads(p)
    m = bd.build_metrics(df, bd.clean_changes(p)[0])
    for s, x in m.items():
        assert np.sign(x["zscore"]) == np.sign(x["current"] - x["mean1y"]) or x["zscore"] == 0
        assert x["var99_1d"] >= x["var95_1d"] > 0
        assert x["es975_1d"] > 0 and x["vol20dUsd"] > 0
        assert 0 <= x["percentileRank"] <= 100


def test_diversification_never_negative():
    for seed in range(5):
        chg, _ = bd.clean_changes(synthetic_prices(seed=seed))
        d = bd.build_diversification(chg)
        # historical VaR is not sub-additive in general, but with these smooth
        # synthetic legs the blend should never be riskier than the weighted sum
        assert d["var95_diversified"] <= d["var95_sumOfLegs"] + 1e-9
        assert abs(sum(d["weights"].values()) - 1) < 1e-6


def test_payload_is_valid_json():
    payload = bd.build_payload(bd.compute_spreads(synthetic_prices()))
    json.dumps(payload, allow_nan=False)
    assert payload["historyStart"] < payload["asOf"]
    assert set(payload["metrics"]) == set(bd.SPREADS)


def test_unsettled_row_is_dropped_before_settlement():
    p = synthetic_prices(end=pd.Timestamp("2026-12-16"))
    morning = pd.Timestamp("2026-12-16 10:00", tz="America/New_York")
    evening = pd.Timestamp("2026-12-16 17:00", tz="America/New_York")
    assert bd.drop_unsettled(p, morning).index[-1] == pd.Timestamp("2026-12-15")
    assert bd.drop_unsettled(p, evening).index[-1] == pd.Timestamp("2026-12-16")


def test_fhs_is_finite_and_positive():
    p = synthetic_prices(n=1200)
    f = bd.build_fhs(bd.clean_changes(p)[0])
    for s in bd.SPREADS:
        for side in ("long", "short"):
            x = f[s][side]
            assert 0 < x["VaR95"] < x["VaR99"] < 50
