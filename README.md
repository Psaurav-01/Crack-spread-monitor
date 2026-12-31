# Crack Spread Risk Monitor

A live refining-margin risk dashboard, plus the research behind it. It covers 20 years of NYMEX crack spreads, a VaR/ES
backtest, and a test of how well futures hedge a real refinery's physical margin.

**Live dashboard:** https://psaurav-01.github.io/Crack-spread-monitor/ (refreshed every US trading day by GitHub Actions)

The same site has a second page, [Trading desk](https://psaurav-01.github.io/Crack-spread-monitor/desk.html), from my
[BarrelIQ](https://github.com/Psaurav-01/barreliq) project: a replay of a fictional oil desk from March to July 2024.

**Data**
- **Yahoo Finance** continuous front-month NYMEX futures, WTI `CL=F`, RBOB `RB=F` and ULSD/heating oil `HO=F`.
  Daily settlements from 3 Jan 2006 to 15 Dec 2026 (5,270 days). The dashboard refetches daily.
- **EIA** NYMEX contracts 1 and 2 for the same three legs, 5 Jan 2006 to 5 Apr 2024. EIA stopped publishing futures
  after that date, so this is used as a roll-handling benchmark only.
- **EIA** daily spot prices: WTI Cushing, Brent, and Gulf Coast and NY Harbor gasoline, ULSD and jet fuel.
  3 Jan 2006 to 8 Dec 2026 (Gulf Coast ULSD from 14 Jun 2006).
- Snapshots are committed in `data/raw/` with the fetch date in the file name, and are fetched by `scripts/fetch_history.py`.

**Spreads** ($/bbl; RBOB and HO are converted from $/gal at 42 gal/bbl)
- 3:2:1 = [2 × RBOB + 1 × HO − 3 × WTI] / 3, which is exactly ⅔ gasoline crack + ⅓ distillate crack.
- Gasoline crack = RBOB − WTI.
- Distillate crack = HO − WTI.

## Results

| Question | Result |
|---|---|
| How much do contract rolls distort risk? | 78% of the 50 largest daily moves in the raw gasoline crack are roll days. Raw front-month data overstates the 3:2:1 99% VaR by **44%** against a same-month benchmark. Dropping roll days (about 1 day in 10) cuts the error to **8%**. |
| Which VaR model works for crack spreads? | Over 4,264 days (Mar 2008 to Dec 2026), **filtered historical simulation** had **44** breaches of the 99% VaR for a long 3:2:1 (43 expected; Kupiec p 0.84), passed Christoffersen and the Acerbi-Szekely ES test, and never hit the Basel red zone. Plain historical simulation had **60** (p 0.01) and spent 5% of days in the red zone. |
| Long vs short | Short-crack hedges are harder to model: crack spikes are sharper than falls. HS had 73 breaches for a short 3:2:1; FHS had 46. |
| Can NYMEX futures hedge a Gulf Coast refinery? | Partly. A crack hedge removes **40%** of weekly margin variance and cuts the weekly 99% VaR from **$11.41 to $8.00/bbl**. The other ~60% is Gulf Coast vs NY Harbor basis (gasoline R² 0.33, distillate 0.66). |
| Which hedge ratio? | A robust (Huber) min-variance ratio is best. The textbook OLS ratio was pushed above 2 by Hurricane Ike and *added* risk in 2010. Hedging only the crude leg **increases** variance by 70%. |

![Roll-day noise](figures/stage1_roll_noise.png)

![Refinery hedge](figures/stage3_hedging.png)

## The dashboard

`docs/index.html` reads `docs/data.json`, which `scripts/build_data.py` rebuilds every weekday at 22:30 UTC, and on every push to `main`.

- **Level and regime:** each spread's level, its z-score and percentile versus the past year, and whether it is rich or cheap.
- **Risk:** 1-day VaR 95/99% and ES 97.5% by historical simulation, plus a filtered-HS 99% VaR for long and short positions.
  All of them exclude roll days.
- **Position:** a refinery panel that converts throughput into daily margin and holding-period VaR. It shows the diversification
  between the gasoline and distillate legs, with no double counting.
- **Data checks:** before publishing, the script checks history length, gaps, price bounds and one-day jumps on recent rows, and how stale the data is.
  Today's unsettled intraday bar is dropped. If any check fails, the job fails and the last good page stays live.
  Tests run before every refresh.

`docs/desk.html` and `docs/desk.json` are copies from BarrelIQ. The daily refresh does not touch them.

## Stages

| Stage | Topic | Note | Script |
|---|---|---|---|
| 0 | Dashboard fixes: summary logic, units, regime badges, P&L double counting, data validation | – | `build_data.py` |
| 1 | 20-year data, roll calendar, roll-adjusted benchmark | [notes/01](notes/01_data_and_rolls.md) | `stage1_data.py` |
| 2 | VaR/ES backtest: HS, normal, EWMA, GARCH-t, FHS; Kupiec, Christoffersen, traffic light, Z2 | [notes/02](notes/02_var_es_backtest.md) | `stage2_backtest.py` |
| 3 | Hedging a Gulf Coast physical margin: basis, min-variance and robust hedge ratios | [notes/03](notes/03_refinery_hedging.md) | `stage3_hedging.py` |

Full tables are in `results/`.

## Settings (fixed before looking at results)

- **Roll days:** the first trading day after expiry. CL expires 3 business days before the 25th of the prior month; RBOB and HO
  on the last business day of the prior month. The benchmark rolls 5 trading days before CL expiry, with every leg in the same delivery month.
- **Backtest:** P&L is the $/bbl change, not % returns, because spreads can be near zero or negative. Rolling window of 500 days;
  GARCH(1,1)-t refitted every 20 days on 1,000 days; VaR 99%, ES 97.5%; 1,000 simulations for the Z2 p-value.
- **Hedging:** weekly changes, Friday to Friday. Hedge ratios are estimated on the previous 104 weeks only.

## Limitations

- After April 2024 there is no free contract-2 data, so roll days are dropped rather than spliced, and the WTI vs product
  delivery-month mismatch (WTI rolls around the 20th, products at month end) is not adjusted.
- The 99% backtests have about 43 expected breaches, so the tests have limited power.
- EIA spot prices are assessments, not a refiner's realised prices. No transaction costs or margining in the hedge test.

## Run it

```
pip install -r requirements.txt
python scripts/fetch_history.py    # optional: new snapshots (needs internet access to EIA and Yahoo)
python scripts/run_all.py          # about 4 minutes, rebuilds results/ and figures/
python scripts/build_data.py       # rebuilds docs/data.json for the dashboard
python -m pytest                   # 25 tests
```

Code: `src/crackmon/` (`rolls.py`, `data.py`, `var_models.py`, `backtest.py`, `hedging.py`). The VaR models and backtests
are adapted from my VaR/ES backtesting project.

*For information and education only; not investment, trading or hedging advice.*
