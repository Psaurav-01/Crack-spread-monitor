"""
Roll calendar for NYMEX WTI (CL), RBOB (RB) and NY Harbor ULSD / heating oil (HO).

Expiry rules (CME contract specs), applied to the trading days present in the data:
* CL: trading terminates 3 business days before the 25th calendar day of the month
  before delivery. If the 25th is not a business day, it terminates 3 business days
  before the last business day preceding the 25th. Both cases are "3 trading days
  before the last trading day on or before the 25th".
* RB, HO: trading terminates on the last business day of the month before delivery.

A continuous front-month series (Yahoo CL=F etc., EIA "contract 1") switches to the
next contract on the first trading day AFTER expiry. The price change on that day
mixes two different contracts, so it is not a P&L anyone earned: the roll day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _month_key(idx: pd.DatetimeIndex) -> np.ndarray:
    return idx.year * 12 + idx.month


def cl_expiry_days(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of the front CL contract in each calendar month of idx."""
    idx = pd.DatetimeIndex(idx).sort_values()
    out = []
    for _, days in pd.Series(idx, index=idx).groupby(_month_key(idx)):
        on_or_before_25 = days[days.dt.day <= 25]
        if on_or_before_25.empty:
            continue
        anchor_pos = idx.get_loc(on_or_before_25.iloc[-1])
        if anchor_pos - 3 >= 0:
            out.append(idx[anchor_pos - 3])
    return pd.DatetimeIndex(out)


def product_expiry_days(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each calendar month (RB and HO expiry)."""
    idx = pd.DatetimeIndex(idx).sort_values()
    s = pd.Series(idx, index=idx)
    last = s.groupby(_month_key(idx)).max()
    return pd.DatetimeIndex(last.values[:-1])      # the final month may be incomplete


def roll_days(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Boolean frame (index = idx): True on the first trading day after each leg's expiry."""
    idx = pd.DatetimeIndex(idx).sort_values()
    pos = pd.Series(np.arange(len(idx)), index=idx)
    out = pd.DataFrame(False, index=idx, columns=["WTI", "RBOB", "HO"])
    for leg, exp in (("WTI", cl_expiry_days(idx)), ("RBOB", product_expiry_days(idx)),
                     ("HO", product_expiry_days(idx))):
        nxt = pos.loc[exp].values + 1
        nxt = nxt[nxt < len(idx)]
        out.iloc[nxt, out.columns.get_loc(leg)] = True
    return out


def front_delivery_month(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Delivery month (as year*12+month) of contract 1 for each leg on each day."""
    idx = pd.DatetimeIndex(idx).sort_values()
    m = _month_key(idx)
    cl_exp = pd.Series(cl_expiry_days(idx))
    cl_exp_by_month = dict(zip(_month_key(pd.DatetimeIndex(cl_exp)), cl_exp))
    after_cl = np.array([d > cl_exp_by_month.get(k, pd.Timestamp.max) for d, k in zip(idx, m)])
    return pd.DataFrame({"WTI": m + 1 + after_cl, "RBOB": m + 1, "HO": m + 1}, index=idx)
