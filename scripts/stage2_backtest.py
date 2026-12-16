"""
Stage 2: backtest 1-day VaR and ES forecasts for the crack spreads, 2008-2026.

P&L = daily change in the crack spread in $/bbl with roll days dropped (Stage 1).
Two positions per spread, because the tails are not symmetric:
  long  = a refiner's natural, unhedged exposure (loses when margins fall)
  short = a refiner that has sold the crack forward as a hedge (loses when margins spike)

Models (rolling 500-day window, forecast for day t uses data to t-1):
  Historical simulation, Normal, EWMA (lambda 0.94), GARCH(1,1)-t, Filtered HS.
Tests: Kupiec coverage and Christoffersen independence for VaR 99%, Basel traffic light,
Acerbi-Szekely Z2 for ES 97.5% (simulated p-value), FZ0 joint score (lower = better).

Run:  python scripts/stage2_backtest.py      (about 5 minutes)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from crackmon import data as D  # noqa: E402
from crackmon import var_models as M  # noqa: E402
from crackmon.backtest import (breaches, christoffersen, fz0_loss, kupiec_pof,  # noqa: E402
                               traffic_light, z2_pvalue)

RES, FIG = ROOT / "results", ROOT / "figures"
WINDOW = 500
N_SIMS = 1000
NAMES = {"Crack_321": "3:2:1", "Crack_Gasoline": "Gasoline", "Crack_Distillate": "Distillate"}


def run_models(pnl: pd.Series) -> dict:
    g, f = M.garch_models(pnl, window=WINDOW, fit_window=1000, refit_every=20)
    return {"Historical sim": M.historical_simulation(pnl, WINDOW),
            "Normal": M.normal_model(pnl, WINDOW),
            "EWMA (0.94)": M.ewma_model(pnl, window=WINDOW),
            "GARCH(1,1)-t": g,
            "Filtered HS": f}


def evaluate(fc, loss: pd.Series) -> dict:
    t = fc.table
    L = loss.loc[t.index]
    h = breaches(L, t["VaR99"])
    _, p_uc = kupiec_pof(h.to_numpy(), 0.01)
    ch = christoffersen(h.to_numpy(), 0.01)
    tl = traffic_light(h)
    z2, p_z2, _ = z2_pvalue(fc, L.to_numpy(), n_sims=N_SIMS)
    return {"days": len(t), "breaches": int(h.sum()), "expected": round(0.01 * len(t), 1),
            "kupiec_p": p_uc, "christ_ind_p": ch["p_ind"],
            "green_pct": 100 * (tl["zone"] == "green").mean(),
            "red_pct": 100 * (tl["zone"] == "red").mean(),
            "Z2": z2, "Z2_p": p_z2,
            "FZ0": fz0_loss(L, t["VaR975"], t["ES975"]),
            "avg_VaR99": t["VaR99"].mean()}


def main():
    y = D.load_yahoo()
    clean, _ = D.clean_changes(y)
    raw = D.raw_changes(y)

    rows, keep = [], {}
    for s, name in NAMES.items():
        pnl_long = clean[s].dropna()
        for side, pnl in (("long", pnl_long), ("short", -pnl_long)):
            loss = -pnl
            fcs = run_models(pnl)
            for mname, fc in fcs.items():
                rows.append({"spread": name, "position": side, "model": mname, **evaluate(fc, loss)})
                print(rows[-1]["spread"], side, mname, rows[-1]["breaches"], "vs", rows[-1]["expected"])
            keep[(s, side)] = (fcs, loss)

    res = pd.DataFrame(rows)
    res.to_csv(RES / "stage2_backtests.csv", index=False, float_format="%.4f")

    # ---- roll noise inside a backtest: HS fed with raw changes, judged on real (clean) days
    pnl_raw = raw["Crack_321"]
    hs_raw = M.historical_simulation(pnl_raw, WINDOW).table
    clean_days = clean["Crack_321"].dropna().index
    tab = hs_raw.loc[hs_raw.index.intersection(clean_days)]
    L = -clean["Crack_321"].loc[tab.index]
    h = breaches(L, tab["VaR99"])
    hs_clean = keep[("Crack_321", "long")][0]["Historical sim"].table
    roll_effect = pd.DataFrame([
        {"input": "raw front month (roll days kept)", "days": len(tab), "breaches": int(h.sum()),
         "expected": 0.01 * len(tab), "kupiec_p": kupiec_pof(h.to_numpy(), 0.01)[1],
         "avg_VaR99": tab["VaR99"].mean()},
        {"input": "clean (roll days dropped)", **{k: v for k, v in res[(res.spread == "3:2:1") & (
            res.position == "long") & (res.model == "Historical sim")].iloc[0].items()
            if k in ("days", "breaches", "expected", "kupiec_p", "avg_VaR99")}},
    ])
    roll_effect.to_csv(RES / "stage2_roll_effect_hs.csv", index=False, float_format="%.4f")

    # ---- figure: 3:2:1 long, P&L vs FHS and HS VaR 99%, breaches marked
    fcs, loss = keep[("Crack_321", "long")]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    pnl = -loss.loc[fcs["Filtered HS"].table.index]
    ax.scatter(pnl.index, pnl, s=3, color="#9AA3AB", label="daily P&L, long 3:2:1 ($/bbl)")
    for mname, c in (("Historical sim", "#3FAE96"), ("Filtered HS", "#E0813E")):
        v = fcs[mname].table["VaR99"]
        ax.plot(v.index, -v, color=c, lw=1, label=f"-VaR 99%, {mname}")
        b = pnl[pnl < -v]
        ax.scatter(b.index, b, s=14, color=c, edgecolor="k", lw=0.3, zorder=3)
    ax.set_ylim(-14, 8)
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_ylabel("$/bbl")
    ax.set_title("3:2:1 crack, long position: 1-day 99% VaR forecasts and breaches (circled), 2008-2026")
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "stage2_var_backtest.png", dpi=140)
    plt.close(fig)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res.round(3).to_string(index=False))
        print(roll_effect.round(3).to_string(index=False))
        first = fcs["Historical sim"].table.index[0].date()
        print(f"Out-of-sample period: {first} to {loss.index[-1].date()}")


if __name__ == "__main__":
    main()
