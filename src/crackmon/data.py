"""
Loading the raw snapshots and turning them into crack spread levels and daily changes.

Three versions of the daily spread change are built, so the effect of roll handling
can be measured rather than assumed:

raw        Yahoo front-month legs, plain day-on-day difference. This is what the old
           dashboard did: roll days and the April 2020 negative WTI print are included.
clean      Yahoo front-month legs, but the change is set to NaN (dropped) on any day
           when one of the spread's legs rolls, and on days when a leg price is <= 0.
matched    EIA contract 1 and 2 (to 2024-04-05 only). Every leg is taken in the SAME
           delivery month, the position is rolled 5 trading days before CL expiry, and
           the change across a roll is measured on one contract. This is the benchmark.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import rolls

GAL_PER_BBL = 42
SPREADS = ["Crack_321", "Crack_Gasoline", "Crack_Distillate"]
LEGS_OF = {"Crack_321": ["WTI", "RBOB", "HO"],
           "Crack_Gasoline": ["WTI", "RBOB"],
           "Crack_Distillate": ["WTI", "HO"]}
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def cracks(wti, rbob, ho) -> pd.DataFrame:
    """Crack spreads in $/bbl from WTI ($/bbl) and RBOB, HO ($/gal)."""
    rb, h = rbob * GAL_PER_BBL, ho * GAL_PER_BBL
    return pd.DataFrame({"Crack_321": (2 * rb + h - 3 * wti) / 3,
                         "Crack_Gasoline": rb - wti,
                         "Crack_Distillate": h - wti})


def latest(pattern: str, raw_dir: Path = RAW_DIR) -> Path:
    files = sorted(raw_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No {pattern} in {raw_dir}")
    return files[-1]


def load_yahoo(path: Path | None = None) -> pd.DataFrame:
    """Yahoo front-month legs. Drops rows with a missing leg and any row dated on or after
    the fetch date (an intraday, not a settlement, price)."""
    path = path or latest("yahoo_front_*.csv")
    df = pd.read_csv(path, index_col=0, parse_dates=True)[["WTI", "RBOB", "HO"]]
    fetch_day = pd.Timestamp(path.stem.split("_")[-1])
    return df.dropna()[lambda d: d.index < fetch_day]


def load_eia(path: Path | None = None) -> pd.DataFrame:
    path = path or latest("eia_futures_*.csv")
    return pd.read_csv(path, index_col=0, parse_dates=True).dropna()


def snapshot_meta(raw_dir: Path = RAW_DIR) -> dict:
    return json.loads(latest("snapshot_2*.json", raw_dir).read_text())


# ---------------------------------------------------------------- daily changes
def raw_changes(prices: pd.DataFrame) -> pd.DataFrame:
    return cracks(prices.WTI, prices.RBOB, prices.HO).diff().iloc[1:]


def clean_changes(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Front-month changes with roll days and non-positive prices dropped.
    Returns (changes with NaNs where dropped, boolean frame of what was dropped and why)."""
    chg = raw_changes(prices)
    rd = rolls.roll_days(prices.index).loc[chg.index]
    nonpos = (prices <= 0) | (prices.shift() <= 0)
    nonpos = nonpos.loc[chg.index]
    dropped = pd.DataFrame(index=chg.index)
    for s in SPREADS:
        legs = LEGS_OF[s]
        dropped[s + "_roll"] = rd[legs].any(axis=1)
        dropped[s + "_nonpos"] = nonpos[legs].any(axis=1)
        chg.loc[dropped[s + "_roll"] | dropped[s + "_nonpos"], s] = np.nan
    return chg, dropped


def _leg_in_month(eia: pd.DataFrame, leg: str, c1_month: pd.Series, target: pd.Series):
    """Price of `leg` for delivery month `target`, using contract 1 or 2; NaN otherwise."""
    k = target - c1_month + 1
    return pd.Series(np.where(k == 1, eia[f"{leg}_1"], np.where(k == 2, eia[f"{leg}_2"], np.nan)),
                     index=eia.index)


def matched_changes(eia: pd.DataFrame, roll_offset: int = 5) -> pd.DataFrame:
    """Same-delivery-month crack changes from EIA contracts 1 and 2.
    Target month D(t) = next month until `roll_offset` trading days before CL expiry,
    then the month after. All legs are priced in D(t) on day t AND on day t-1."""
    idx = eia.index
    c1 = rolls.front_delivery_month(idx)
    m = pd.Series(idx.year * 12 + idx.month, index=idx)
    pos = pd.Series(np.arange(len(idx)), index=idx)
    roll_date = {}
    for d in rolls.cl_expiry_days(idx):
        p = pos[d] - roll_offset
        if p >= 0:
            roll_date[d.year * 12 + d.month] = idx[p]
    target = pd.Series([mk + 1 + (d > roll_date.get(mk, pd.Timestamp.max)) for d, mk in zip(idx, m)],
                       index=idx)
    out = {}
    lvl_today = cracks(*[_leg_in_month(eia, L, c1[L], target) for L in ("WTI", "RBOB", "HO")])
    # yesterday's prices of TODAY's target month
    prev = eia.shift()
    c1_prev = c1.shift()
    tgt = target
    legs_prev = []
    for L in ("WTI", "RBOB", "HO"):
        k = tgt - c1_prev[L] + 1
        legs_prev.append(pd.Series(np.where(k == 1, prev[f"{L}_1"], np.where(k == 2, prev[f"{L}_2"], np.nan)),
                                   index=idx))
    lvl_yday = cracks(*legs_prev)
    out = (lvl_today - lvl_yday).iloc[1:]
    out.attrs["target_month"] = target
    return out, lvl_today


def load_eia_spot(path: Path | None = None) -> pd.DataFrame:
    """EIA daily spot prices (Stage 3). Rows where any column is missing are dropped by the
    caller as needed; ULSD series start on 2006-06-14."""
    path = path or latest("eia_spot_*.csv")
    return pd.read_csv(path, index_col=0, parse_dates=True)


def snapshot_meta_spot(raw_dir: Path = RAW_DIR) -> dict:
    return json.loads(latest("snapshot_spot_*.json", raw_dir).read_text())
