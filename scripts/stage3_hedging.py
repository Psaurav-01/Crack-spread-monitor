"""
Stage 3: how well do NYMEX crack futures hedge a Gulf Coast refinery's physical margin?

Exposure (per barrel of crude run): the Gulf Coast physical 3:2:1 margin from EIA spot prices,
    [2 x GC conventional gasoline + 1 x GC ULSD] x 42 - 3 x WTI Cushing, / 3.
The refiner is long this margin and hedges by SELLING crack futures (NY Harbor RBOB and
ULSD against WTI, front month, roll days dropped as in Stage 1).

Weekly changes, Friday to Friday. Hedge ratios are re-estimated every week by OLS on the
previous 104 weeks only, so every hedged result below is out of sample.

Strategies (per barrel of margin):
  unhedged          no hedge
  crude only        buy 1 bbl WTI futures per bbl of crude (locks the input cost only)
  naive 1:1         sell 1 NYMEX 3:2:1 crack per bbl
  min-var 3:2:1     sell h x NYMEX 3:2:1 crack, h = rolling OLS beta
  min-var by leg    sell b1 x gasoline crack + b2 x distillate crack, rolling OLS
  robust 3:2:1      as min-var 3:2:1 but Huber regression, so outlier weeks
                    (Hurricane Ike, Sep 2008) cannot dominate the ratio

Run:  python scripts/stage3_hedging.py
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
from crackmon import data as D, hedging as H, rolls  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
WINDOW = 104                 # weeks used to estimate each hedge ratio
BARRELS = 1_000_000          # example hedge size for the $ figures (about 10 days of a 100 kb/d refinery)


def leg_changes_clean(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily change of each futures leg, NaN on that leg's own roll day (and non-positive prices)."""
    chg = prices.diff().iloc[1:]
    rd = rolls.roll_days(prices.index).loc[chg.index]
    bad = rd | (prices <= 0).loc[chg.index] | (prices.shift() <= 0).loc[chg.index]
    return chg.mask(bad)


def var_es(x: pd.Series, a=0.99):
    x = x.dropna()
    q = x.quantile(1 - a)
    return -q, -x[x <= q].mean()


def main():
    spot = D.load_eia_spot()
    y = D.load_yahoo()
    meta = D.snapshot_meta_spot()

    gc = H.gulf_coast_margins(spot).dropna()
    fut_clean, _ = D.clean_changes(y)
    legs = leg_changes_clean(y)

    ws = H.weekly_level_change(gc)
    wf = H.weekly_sum(fut_clean)
    wl = H.weekly_sum(legs)
    last_full_week = gc.index[-1] - pd.offsets.Week(weekday=4)        # Friday on/before last spot date
    df = ws.join(wf, how="inner").join(wl[["WTI"]], how="inner").loc[:last_full_week].dropna()
    # 20 April 2020: WTI spot -$36.98 makes the physical margin +$40 for one day; weekly changes span
    # the whole squeeze, so it is kept, but the weeks around it are reported in the console.

    y_ = df["GC_321"]
    h321 = H.rolling_ols(y_, df[["Crack_321"]], WINDOW)["Crack_321"]
    hleg = H.rolling_ols(y_, df[["Crack_Gasoline", "Crack_Distillate"]], WINDOW)
    hrob = H.rolling_ols(y_, df[["Crack_321"]], WINDOW, robust=True)["Crack_321"]
    oos = h321.dropna().index
    pnl = pd.DataFrame({
        "unhedged": y_,
        "crude only": y_ + df["WTI"],
        "naive 1:1": y_ - df["Crack_321"],
        "min-var 3:2:1": y_ - h321 * df["Crack_321"],
        "min-var by leg": y_ - hleg["Crack_Gasoline"] * df["Crack_Gasoline"]
                              - hleg["Crack_Distillate"] * df["Crack_Distillate"],
        "robust 3:2:1": y_ - hrob * df["Crack_321"],
    }).loc[oos]

    rows = []
    for k in pnl:
        v, e = var_es(pnl[k])
        rows.append({"strategy": k,
                     "variance_reduction_pct": 100 * H.hedge_effectiveness(pnl["unhedged"], pnl[k]),
                     "weekly_std_per_bbl": pnl[k].std(),
                     "weekly_VaR99_per_bbl": v, "weekly_ES99_per_bbl": e,
                     f"weekly_VaR99_usd_{BARRELS // 1_000_000}m_bbl": v * BARRELS})
    summary = pd.DataFrame(rows)
    summary.to_csv(RES / "stage3_hedge_summary.csv", index=False, float_format="%.4f")

    # in-sample: how much of each Gulf Coast margin do NY Harbor futures explain?
    insample = []
    for spot_col, fut_col in (("GC_321", "Crack_321"), ("GC_Gasoline", "Crack_Gasoline"),
                              ("GC_Distillate", "Crack_Distillate")):
        x, yy = df[fut_col], df[spot_col]
        beta = np.cov(yy, x)[0, 1] / x.var()
        insample.append({"physical": spot_col, "futures": fut_col, "weeks": len(df),
                         "corr": yy.corr(x), "R2": yy.corr(x) ** 2, "beta": beta})
    pd.DataFrame(insample).to_csv(RES / "stage3_insample_fit.csv", index=False, float_format="%.4f")

    # year by year effectiveness
    by_year = pd.DataFrame({k: pnl.groupby(pnl.index.year).apply(
        lambda g: 100 * (1 - g[k].var() / g["unhedged"].var())) for k in
        ["naive 1:1", "min-var 3:2:1", "min-var by leg", "robust 3:2:1"]})
    by_year.to_csv(RES / "stage3_effectiveness_by_year.csv", float_format="%.1f")

    ratios = pd.concat([h321.rename("h_321"), hrob.rename("h_321_robust"), hleg.add_prefix("h_")],
                       axis=1).dropna()
    ratios.to_csv(RES / "stage3_hedge_ratios.csv", float_format="%.4f")

    # basis: Gulf Coast vs NY Harbor
    basis = pd.DataFrame({"gasoline_GC_minus_NYH": (spot.Gas_GC - spot.Gas_NYH) * 42,
                          "ulsd_GC_minus_NYH": (spot.ULSD_GC - spot.ULSD_NYH) * 42}).dropna()
    basis.describe().T.to_csv(RES / "stage3_basis_stats.csv", float_format="%.3f")

    # ---- figure: hedge ratios and effectiveness by year
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    ax[0].plot(ratios.index, ratios["h_321"], color="#E0813E", label="3:2:1 futures, OLS")
    ax[0].plot(ratios.index, ratios["h_321_robust"], color="#7A5195", label="3:2:1 futures, robust (Huber)")
    ax[0].plot(ratios.index, ratios["h_Crack_Gasoline"], color="#3FAE96", label="gasoline crack (by-leg)")
    ax[0].plot(ratios.index, ratios["h_Crack_Distillate"], color="#D6A536", label="distillate crack (by-leg)")
    ax[0].axhline(1, color="grey", lw=0.6, ls="--")
    ax[0].set_title("Min-variance hedge ratios (rolling 104 weeks)")
    ax[0].legend(frameon=False, fontsize=8)
    by_year[["naive 1:1", "min-var 3:2:1", "robust 3:2:1"]].plot.bar(
        ax=ax[1], color=["#9AA3AB", "#E0813E", "#7A5195"], width=0.8)
    ax[1].axhline(0, color="black", lw=0.6)
    ax[1].set_ylim(-60, 100)
    ax[1].set_ylabel("% of weekly variance removed")
    ax[1].set_title("Hedge effectiveness by year (out of sample)")
    ax[1].set_xlabel("")
    ax[1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "stage3_hedging.png", dpi=140)
    plt.close(fig)

    print(f"Spot: EIA, {spot.index[0].date()} to {spot.index[-1].date()} "
          f"(ULSD from {spot['ULSD_GC'].first_valid_index().date()}); fetched {meta['fetched_utc']}")
    print(f"Weekly sample {df.index[0].date()} to {df.index[-1].date()} ({len(df)} weeks); "
          f"out of sample from {oos[0].date()} ({len(oos)} weeks)")
    print(pd.DataFrame(insample).round(3).to_string(index=False))
    print(summary.round(3).to_string(index=False))
    print("Effectiveness by year (%):\n", by_year.round(0).to_string())
    print("Basis GC - NYH ($/bbl):\n", basis.describe().round(2).to_string())
    print("Largest unhedged weekly moves:\n", y_.abs().nlargest(5).round(1).to_string())


if __name__ == "__main__":
    main()
