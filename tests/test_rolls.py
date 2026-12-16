"""Roll calendar and roll-adjusted changes."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from crackmon import data as D, rolls  # noqa: E402

# NYSE-style business days are close enough to NYMEX for these checks
DAYS = pd.bdate_range("2006-01-02", "2020-12-31").difference(pd.to_datetime([
    "2006-01-16", "2008-05-26", "2020-04-10", "2020-05-25", "2020-12-25"]))


@pytest.mark.parametrize("expiry", ["2006-01-20", "2008-05-20", "2020-04-21"])
def test_known_cl_expiries(expiry):
    """Published last trading days of CL Feb-06, Jun-08 and May-20."""
    assert pd.Timestamp(expiry) in rolls.cl_expiry_days(DAYS)


def test_product_expiry_is_last_trading_day_of_month():
    exp = rolls.product_expiry_days(DAYS)
    assert pd.Timestamp("2020-04-30") in exp and pd.Timestamp("2008-02-29") in exp
    assert len(exp) == len(set(zip(exp.year, exp.month)))


def test_roll_day_is_first_day_after_expiry():
    rd = rolls.roll_days(DAYS)
    assert rd.loc["2020-04-22", "WTI"] and not rd.loc["2020-04-21", "WTI"]
    assert rd.loc["2020-05-01", "RBOB"] and rd.loc["2020-05-01", "HO"]
    assert rd["WTI"].sum() == pytest.approx(len(DAYS) / 21, rel=0.05)   # about once a month


def test_front_month_mismatch_window():
    """Between CL expiry (~20th) and month end, CL front is one month further out."""
    fm = rolls.front_delivery_month(DAYS)
    late_april, mid_april = fm.loc["2020-04-24"], fm.loc["2020-04-15"]
    assert late_april.WTI == late_april.RBOB + 1
    assert mid_april.WTI == mid_april.RBOB


def _toy_curve():
    """Legs whose contracts never move but each later month is $5 / $0.10 dearer, so every
    true P&L is zero and any non-zero change is a roll artefact."""
    idx = DAYS[(DAYS >= "2019-01-01") & (DAYS <= "2020-12-31")]
    fm = rolls.front_delivery_month(idx)
    eia = pd.DataFrame(index=idx)
    for leg, base, step in (("WTI", 50.0, 5.0), ("RBOB", 1.5, 0.10), ("HO", 1.8, 0.10)):
        month0 = fm[leg] - fm[leg].iloc[0]
        eia[f"{leg}_1"] = base + step * month0
        eia[f"{leg}_2"] = base + step * (month0 + 1)
    return eia


def test_raw_changes_show_roll_jumps_but_matched_do_not():
    eia = _toy_curve()
    front = eia[["WTI_1", "RBOB_1", "HO_1"]].set_axis(["WTI", "RBOB", "HO"], axis=1)
    raw = D.raw_changes(front)
    assert raw.abs().max().max() > 1                 # rolls create fake moves
    clean, _ = D.clean_changes(front)
    assert clean.abs().max().max() < 1e-9            # dropping roll days removes them
    matched, _ = D.matched_changes(eia)
    assert matched.dropna().abs().max().max() < 1e-9  # same-month changes are exactly zero
