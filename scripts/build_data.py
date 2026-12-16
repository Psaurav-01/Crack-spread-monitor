"""
build_data.py
Pulls WTI, RBOB, and Heating Oil futures, computes the 3:2:1, gasoline, and
distillate crack spreads, derives risk metrics, and writes docs/data.json —
the single data file the dashboard reads at load time.

Run manually:
    python scripts/build_data.py

Runs automatically once a day via .github/workflows/refresh-data.yml.
If the downloaded data fails any sanity check the script exits with an error
and does NOT overwrite docs/data.json, so the live page keeps the last good data.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from crackmon.data import clean_changes  # noqa: E402
from crackmon.var_models import fhs_latest  # noqa: E402

TICKERS = {"WTI": "CL=F", "RBOB": "RB=F", "HO": "HO=F"}
START = "2006-01-01"            # RBOB futures began trading in late 2005
GAL_PER_BBL = 42
WINDOW = 252                     # trailing window (trading days) for z-score, percentile, VaR
SPREADS = ["Crack_321", "Crack_Gasoline", "Crack_Distillate"]
LEGS = ["WTI", "RBOB", "HO"]
OUT_PATH = Path(__file__).resolve().parent.parent / "docs" / "data.json"

# Sanity limits for the downloaded legs.
MIN_ROWS = WINDOW + 30           # need a full trailing year plus a buffer
MAX_STALE_DAYS = 7               # calendar days between last data point and run date
MAX_ABS_LEG_MOVE = 0.25          # 25% one-day move in any leg is treated as a bad print
RECENT = 60                      # price-bound and jump checks apply to the newest rows only;
                                 # history contains genuine extremes (2008, April 2020)
PRICE_BOUNDS = {"WTI": (5, 300), "RBOB": (0.3, 8), "HO": (0.3, 10)}   # $/bbl, $/gal, $/gal


class DataQualityError(RuntimeError):
    pass


def fetch_prices() -> pd.DataFrame:
    import yfinance as yf  # imported here so tests can run without network access

    raw = {}
    for name, ticker in TICKERS.items():
        df = yf.download(ticker, start=START, interval="1d",
                         progress=False, auto_adjust=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.empty or "Close" not in df:
            raise DataQualityError(f"No data returned for {ticker}.")
        raw[name] = df["Close"]
    return drop_unsettled(pd.DataFrame(raw).dropna())


def drop_unsettled(prices: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Yahoo returns today's bar while the market is still trading. NYMEX energy settles at
    14:30 New York time, so before 15:30 New York time today's row is dropped."""
    now = pd.Timestamp.now(tz="America/New_York") if now is None else now
    if now.hour * 60 + now.minute < 15 * 60 + 30:
        prices = prices[prices.index < now.tz_localize(None).normalize()]
    return prices


def validate_prices(prices: pd.DataFrame, today: pd.Timestamp | None = None) -> None:
    """Raise DataQualityError if the price panel looks wrong. Checks:
    enough history, no gaps/NaNs, prices inside plausible bounds,
    no absurd one-day jumps, and the last date is recent."""
    if list(prices.columns) != LEGS:
        raise DataQualityError(f"Expected columns {LEGS}, got {list(prices.columns)}.")
    if len(prices) < MIN_ROWS:
        raise DataQualityError(f"Only {len(prices)} rows; need at least {MIN_ROWS}.")
    if prices.isna().any().any():
        raise DataQualityError("Price panel contains NaNs.")
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise DataQualityError("Dates are not strictly increasing.")
    recent = prices.iloc[-RECENT:]
    for leg, (lo, hi) in PRICE_BOUNDS.items():
        bad = recent[(recent[leg] < lo) | (recent[leg] > hi)]
        if not bad.empty:
            raise DataQualityError(
                f"{leg} outside [{lo}, {hi}] on {bad.index[0].date()}: {bad[leg].iloc[0]}")
    moves = prices.pct_change().abs().iloc[-RECENT:]
    hits = moves.gt(MAX_ABS_LEG_MOVE)
    if hits.any().any():
        d = hits.any(axis=1).idxmax()
        leg = hits.loc[d].idxmax()
        mv = moves.loc[d, leg]
        raise DataQualityError(f"{leg} moved {mv:.0%} on {d.date()}, likely a bad print.")
    today = pd.Timestamp.today().normalize() if today is None else today
    stale = (today - prices.index[-1]).days
    if stale > MAX_STALE_DAYS:
        raise DataQualityError(f"Last data point is {stale} days old ({prices.index[-1].date()}).")


def compute_spreads(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices.copy()
    df["RBOB_bbl"] = df["RBOB"] * GAL_PER_BBL
    df["HO_bbl"] = df["HO"] * GAL_PER_BBL
    df["Crack_321"] = (2 * df["RBOB_bbl"] + df["HO_bbl"] - 3 * df["WTI"]) / 3
    df["Crack_Gasoline"] = df["RBOB_bbl"] - df["WTI"]
    df["Crack_Distillate"] = df["HO_bbl"] - df["WTI"]
    return df


def hist_var_es(changes, alpha: float) -> tuple[float, float]:
    """Historical-simulation VaR and ES of a P&L series at tail probability alpha
    (e.g. 0.05 for 95%). Both are returned as POSITIVE loss numbers.
    VaR = -(alpha quantile); ES = -(mean of the outcomes at or below that quantile)."""
    x = np.asarray(changes, dtype=float)
    q = np.quantile(x, alpha)
    return float(-q), float(-x[x <= q].mean())


def build_metrics(df: pd.DataFrame, chg_all: pd.DataFrame) -> dict:
    """chg_all: daily spread changes with roll days dropped (NaN)."""
    metrics = {}
    for s in SPREADS:
        ser = df[s]
        chg = chg_all[s].dropna()
        window = ser.iloc[-WINDOW:]
        chg_w = chg.iloc[-WINDOW:]
        current = float(ser.iloc[-1])
        mean_1y, std_1y = float(window.mean()), float(window.std())
        var95, es95 = hist_var_es(chg_w, 0.05)
        var99, es99 = hist_var_es(chg_w, 0.01)
        _, es975 = hist_var_es(chg_w, 0.025)
        metrics[s] = {
            "current": round(current, 2),
            "mean1y": round(mean_1y, 2),
            "std1y": round(std_1y, 2),
            "min1y": round(float(window.min()), 2),
            "max1y": round(float(window.max()), 2),
            "zscore": round((current - mean_1y) / std_1y, 2),
            # share of the trailing-year days on which the spread was BELOW today's level
            "percentileRank": round(float((window < current).mean() * 100), 1),
            # volatility of daily $ changes, annualised: units are $/bbl, not %
            "vol20dUsd": round(float(chg.iloc[-20:].std() * np.sqrt(252)), 2),
            "vol60dUsd": round(float(chg.iloc[-60:].std() * np.sqrt(252)), 2),
            # positive numbers = loss in $/bbl over one day
            "var95_1d": round(var95, 2),
            "var99_1d": round(var99, 2),
            "es95_1d": round(es95, 2),
            "es975_1d": round(es975, 2),
            "es99_1d": round(es99, 2),
            "chg1d": round(float(ser.iloc[-1] - ser.iloc[-2]), 2),
            "chg5d": round(float(ser.iloc[-1] - ser.iloc[-6]), 2),
            "chg1m": round(float(ser.iloc[-1] - ser.iloc[-22]), 2),
        }
    return metrics


def build_diversification(chg_all: pd.DataFrame) -> dict:
    """The 3:2:1 crack is exactly 2/3 gasoline crack + 1/3 distillate crack.
    Compare the VaR of that blend (diversified) with the weighted sum of the
    two legs' stand-alone VaRs (undiversified), over the same trailing window."""
    chg = chg_all[["Crack_Gasoline", "Crack_Distillate"]].dropna().iloc[-WINDOW:]
    w = {"Crack_Gasoline": 2 / 3, "Crack_Distillate": 1 / 3}
    blend = sum(w[k] * chg[k] for k in w)
    out = {"weights": {k: round(v, 6) for k, v in w.items()},
           "windowStart": chg.index[0].strftime("%Y-%m-%d"),
           "corrGasDist": round(float(chg.corr().iloc[0, 1]), 2)}
    for label, alpha in (("95", 0.05), ("99", 0.01)):
        div = hist_var_es(blend, alpha)[0]
        undiv = sum(w[k] * hist_var_es(chg[k], alpha)[0] for k in w)
        out[f"var{label}_diversified"] = round(div, 2)
        out[f"var{label}_sumOfLegs"] = round(undiv, 2)
        out[f"benefit{label}Pct"] = round((1 - div / undiv) * 100, 1)
    return out


def build_fhs(chg_all: pd.DataFrame) -> dict:
    """Filtered historical simulation VaR/ES (GARCH(1,1)-t volatility x empirical standardised
    residuals), the model that passed the 2008-2026 backtest (scripts/stage2_backtest.py)."""
    out = {}
    for s in SPREADS:
        f = fhs_latest(chg_all[s].dropna(), fit_window=1000)
        out[s] = {side: {k: round(v, 2) for k, v in f[side].items()} for side in ("long", "short")}
    return out


def build_payload(df: pd.DataFrame) -> dict:
    series = {}
    for col in SPREADS:
        series[col] = [{"d": d.strftime("%Y-%m-%d"), "v": round(float(v), 2)} for d, v in df[col].items()]
    for col in LEGS:
        series[col] = [{"d": d.strftime("%Y-%m-%d"), "v": round(float(v), 3)} for d, v in df[col].items()]

    chg_all, dropped = clean_changes(df[LEGS])
    chg_w = chg_all.dropna().iloc[-WINDOW:]
    corr = chg_w.corr().round(2).to_dict()
    roll_in_window = int(dropped.loc[chg_w.index[0]:, "Crack_321_roll"].sum())

    return {
        "asOf": df.index[-1].strftime("%Y-%m-%d"),
        "historyStart": df.index[0].strftime("%Y-%m-%d"),
        "nObs": int(len(df)),
        "window": WINDOW,
        "series": series,
        "metrics": build_metrics(df, chg_all),
        "correlations": corr,
        "diversification": build_diversification(chg_all),
        "rollDaysExcluded": roll_in_window,
        "fhs": build_fhs(chg_all),
    }


def main():
    prices = fetch_prices()
    validate_prices(prices)
    df = compute_spreads(prices)
    payload = build_payload(df)
    text = json.dumps(payload, allow_nan=False)   # fail rather than write invalid JSON
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(text)
    print(f"Wrote {OUT_PATH}: {payload['historyStart']} to {payload['asOf']}, "
          f"3:2:1 = ${payload['metrics']['Crack_321']['current']}/bbl")


if __name__ == "__main__":
    main()
