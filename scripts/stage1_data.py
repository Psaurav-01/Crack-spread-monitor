"""
Stage 1: 20 years of crack spread data and the effect of roll handling.

Inputs  data/raw/yahoo_front_<date>.csv, data/raw/eia_futures_<date>.csv (scripts/fetch_history.py)
Outputs results/stage1_*.csv, figures/stage1_*.png

Run:  python scripts/stage1_data.py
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
from crackmon import data as D, rolls  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
NAMES = {"Crack_321": "3:2:1", "Crack_Gasoline": "Gasoline", "Crack_Distillate": "Distillate"}
COLORS = {"Crack_321": "#E0813E", "Crack_Gasoline": "#3FAE96", "Crack_Distillate": "#D6A536"}


def stats(x: pd.Series) -> dict:
    x = x.dropna()
    q01, q05, q025 = x.quantile([0.01, 0.05, 0.025])
    return {"n": len(x), "std": x.std(), "VaR95": -q05, "VaR99": -q01,
            "ES97.5": -x[x <= q025].mean(), "kurtosis": x.kurt(), "max_abs": x.abs().max()}


def main():
    y, e = D.load_yahoo(), D.load_eia()
    meta = D.snapshot_meta()

    # ---- data summary
    rows = []
    for leg, t in (("WTI", "CL=F"), ("RBOB", "RB=F"), ("HO", "HO=F")):
        rows.append({"source": f"Yahoo {t} (front month)", "first": y.index[0].date(),
                     "last": y.index[-1].date(), "rows": len(y)})
    for c in e.columns:
        rows.append({"source": f"EIA {meta['eia'][c]['code']} ({c})", "first": e.index[0].date(),
                     "last": e.index[-1].date(), "rows": len(e)})
    pd.DataFrame(rows).to_csv(RES / "stage1_data_summary.csv", index=False)

    # ---- does Yahoo's front month match EIA contract 1?
    j = y.join(e, how="inner")
    match = {leg: float(((j[leg] - j[f"{leg}_1"]).abs() <= 0.002 * j[leg].abs()).mean())
             for leg in ("WTI", "RBOB", "HO")}
    pd.Series(match, name="share_of_days_within_0.2pct").to_csv(RES / "stage1_yahoo_vs_eia_c1.csv")

    # ---- three versions of the daily change
    raw = D.raw_changes(y)
    clean, dropped = D.clean_changes(y)
    matched, _ = D.matched_changes(e)
    overlap = slice(e.index[1], e.index[-1])
    comp = []
    for s in D.SPREADS:
        for name, ser in (("raw (front month, all days)", raw[s]), ("clean (roll days dropped)", clean[s]),
                          ("matched (EIA same-month, benchmark)", matched[s])):
            comp.append({"spread": NAMES[s], "method": name, **stats(ser[overlap])})
        both = pd.concat([clean[s], matched[s]], axis=1, join="inner").dropna()
        comp.append({"spread": NAMES[s], "method": "corr(clean, matched)",
                     "n": len(both), "std": both.corr().iloc[0, 1]})
    comp = pd.DataFrame(comp)
    comp.to_csv(RES / "stage1_roll_comparison.csv", index=False, float_format="%.4f")

    full = pd.DataFrame([{"spread": NAMES[s], **stats(clean[s])} for s in D.SPREADS])
    full.to_csv(RES / "stage1_clean_full_period.csv", index=False, float_format="%.4f")

    n_roll = int(dropped["Crack_321_roll"].sum())
    n_nonpos = int(dropped["Crack_321_nonpos"].sum())

    # ---- worst raw days: how many are roll days?
    worst = raw["Crack_Gasoline"].abs().nlargest(50)
    share_roll_in_worst = float(dropped.loc[worst.index, "Crack_Gasoline_roll"].mean())

    # ---- figure 1: 20-year history of the three cracks
    lv = D.cracks(y.WTI, y.RBOB, y.HO)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for s in D.SPREADS:
        ax.plot(lv.index, lv[s], lw=0.8, color=COLORS[s], label=NAMES[s])
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("$/bbl")
    ax.set_title(f"NYMEX crack spreads, front month, {y.index[0].date()} to {y.index[-1].date()}")
    ax.legend(loc="upper left", frameon=False)
    ax.annotate("20 Apr 2020: WTI May contract settles at -$37.63", xy=(pd.Timestamp("2020-04-20"),
                lv.loc["2020-04-20", "Crack_Gasoline"]), xytext=(pd.Timestamp("2012-01-01"), 75),
                arrowprops=dict(arrowstyle="->", color="grey"), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "stage1_history.png", dpi=140)
    plt.close(fig)

    # ---- figure 2: roll noise in the gasoline crack
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    g = raw["Crack_Gasoline"].loc["2015":]
    is_roll = dropped.loc[g.index, "Crack_Gasoline_roll"]
    axes[0].scatter(g.index[~is_roll], g[~is_roll], s=4, color="#9AA3AB", label="normal day")
    axes[0].scatter(g.index[is_roll], g[is_roll], s=14, color="#C1392B", label="roll day")
    axes[0].set_ylim(-25, 25)
    axes[0].set_title("Gasoline crack, daily change ($/bbl), raw front-month series: roll days in red")
    axes[0].legend(frameon=False, loc="lower left")
    c = clean["Crack_Gasoline"].loc["2015":].dropna()
    axes[1].scatter(c.index, c, s=4, color="#3FAE96")
    axes[1].set_ylim(-25, 25)
    axes[1].set_title("Same series with roll days dropped")
    for a in axes:
        a.axhline(0, color="grey", lw=0.5)
        a.set_ylabel("$/bbl")
    fig.tight_layout()
    fig.savefig(FIG / "stage1_roll_noise.png", dpi=140)
    plt.close(fig)

    # ---- console summary
    print(f"Yahoo front month: {y.index[0].date()} to {y.index[-1].date()}, {len(y)} days")
    print(f"EIA contracts 1-2: {e.index[0].date()} to {e.index[-1].date()}, {len(e)} days")
    print("Yahoo front = EIA contract 1 (within 0.2%):", {k: f"{v:.1%}" for k, v in match.items()})
    print(f"Changes dropped: {n_roll} roll days ({n_roll / len(raw):.1%}), {n_nonpos} non-positive-price days")
    print(f"Share of the 50 largest raw gasoline-crack moves that fall on roll days: {share_roll_in_worst:.0%}")
    print(comp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
