"""
fetch_history.py
Downloads the long daily history used for the research stages (backtest, hedging)
and saves dated snapshots in data/raw/ so every result is reproducible.

Sources
1. EIA, NYMEX futures prices, contracts 1 and 2 (daily settlement), no API key:
     WTI  (Cushing)        RCLC1 / RCLC2                        $/bbl
     RBOB (NY Harbor)      EER_EPMRR_PE1/PE2_Y35NY_DPG          $/gal
     No.2 heating oil/ULSD EER_EPD2F_PE1/PE2_Y35NY_DPG          $/gal
   Having contract 2 lets us build roll-adjusted daily changes.
2. EIA spot prices (physical, daily), for the refinery hedge analysis:
     WTI Cushing RWTC, Brent RBRTE ($/bbl); Gulf Coast and NY Harbor conventional regular
     gasoline and ULSD, Gulf Coast jet fuel ($/gal).
3. Yahoo Finance continuous front month CL=F, RB=F, HO=F (what the live dashboard uses),
   kept as a cross-check.

Run:  python scripts/fetch_history.py              (everything)
      python scripts/fetch_history.py --spot-only  (EIA spot prices only)
"""
import argparse
import io
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import requests

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
START = "2006-01-01"     # RBOB futures began trading Oct 2005; use full calendar years from 2006

EIA_BASE = "https://www.eia.gov/dnav/pet/hist_xls/{}d.xls"
EIA_SERIES = {
    "WTI_1": "RCLC1", "WTI_2": "RCLC2",
    "RBOB_1": "EER_EPMRR_PE1_Y35NY_DPG", "RBOB_2": "EER_EPMRR_PE2_Y35NY_DPG",
    "HO_1": "EER_EPD2F_PE1_Y35NY_DPG", "HO_2": "EER_EPD2F_PE2_Y35NY_DPG",
}
EIA_SPOT = {
    "WTI_spot": "RWTC", "Brent_spot": "RBRTE",
    "Gas_GC": "EER_EPMRU_PF4_RGC_DPG", "Gas_NYH": "EER_EPMRU_PF4_Y35NY_DPG",
    "ULSD_GC": "EER_EPD2DXL0_PF4_RGC_DPG", "ULSD_NYH": "EER_EPD2DXL0_PF4_Y35NY_DPG",
    "Jet_GC": "EER_EPJK_PF4_RGC_DPG",
}
YAHOO = {"WTI": "CL=F", "RBOB": "RB=F", "HO": "HO=F"}
HEADERS = {"User-Agent": "Mozilla/5.0 (research script)"}


def fetch_eia(code: str) -> pd.Series:
    r = requests.get(EIA_BASE.format(code), headers=HEADERS, timeout=60)
    r.raise_for_status()
    df = pd.read_excel(io.BytesIO(r.content), sheet_name="Data 1", skiprows=2)
    df.columns = ["date", "value"] + list(df.columns[2:])
    s = pd.Series(pd.to_numeric(df["value"], errors="coerce").values,
                  index=pd.to_datetime(df["date"]), name=code).dropna()
    return s[s.index >= START].sort_index()


def fetch_yahoo(ticker: str) -> pd.Series:
    import yfinance as yf
    df = yf.download(ticker, start=START, interval="1d", progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df["Close"].dropna()


def describe(s: pd.Series) -> dict:
    return {"first": s.index[0].strftime("%Y-%m-%d"), "last": s.index[-1].strftime("%Y-%m-%d"),
            "rows": int(len(s)), "min": round(float(s.min()), 4), "max": round(float(s.max()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spot-only", action="store_true")
    spot_only = ap.parse_args().spot_only
    RAW.mkdir(parents=True, exist_ok=True)
    stamp = date.today().isoformat()
    meta = {"fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "start_requested": START, "eia": {}, "eia_spot": {}, "yahoo": {}}

    eia = {}
    for name, code in ({} if spot_only else EIA_SERIES).items():
        try:
            eia[name] = fetch_eia(code)
            meta["eia"][name] = {"code": code, "url": EIA_BASE.format(code), **describe(eia[name])}
        except Exception as e:                       # report and carry on
            meta["eia"][name] = {"code": code, "error": repr(e)}
    if eia:
        out = pd.DataFrame(eia).sort_index()
        out.index.name = "date"
        out.to_csv(RAW / f"eia_futures_{stamp}.csv")

    spot = {}
    for name, code in EIA_SPOT.items():
        try:
            spot[name] = fetch_eia(code)
            meta["eia_spot"][name] = {"code": code, "url": EIA_BASE.format(code), **describe(spot[name])}
        except Exception as e:
            meta["eia_spot"][name] = {"code": code, "error": repr(e)}
    if spot:
        out = pd.DataFrame(spot).sort_index()
        out.index.name = "date"
        out.to_csv(RAW / f"eia_spot_{stamp}.csv")

    yah = {}
    for name, t in ({} if spot_only else YAHOO).items():
        try:
            yah[name] = fetch_yahoo(t)
            meta["yahoo"][name] = {"ticker": t, **describe(yah[name])}
        except Exception as e:
            meta["yahoo"][name] = {"ticker": t, "error": repr(e)}
    if yah:
        out = pd.DataFrame(yah).sort_index()
        out.index.name = "date"
        out.to_csv(RAW / f"yahoo_front_{stamp}.csv")

    (RAW / f"snapshot_{'spot_' if spot_only else ''}{stamp}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
