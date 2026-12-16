# 2. VaR and ES backtest

## Setup

* **P&L:** the daily change in each crack spread in $/bbl, with roll days dropped (note 1). Changes are used,
  not % returns, because a spread can be near zero or negative.
* **Two positions per spread, because the tails differ:**
  * **long:** a refiner's natural margin. It loses when cracks collapse (2008, 2020).
  * **short:** a refiner that sold the crack forward as a hedge. It loses when cracks spike (Hurricane Harvey 2017, the 2022 diesel squeeze).
* **Models:** historical simulation (HS), normal, EWMA (λ = 0.94), GARCH(1,1) with Student-t errors,
  and filtered HS (FHS = GARCH volatility × empirical standardised shocks). All use a rolling 500-day window.
  Code is adapted from the VaR/ES backtesting project.
* **Out-of-sample:** 17 Mar 2008 to 15 Dec 2026, 4,264 days, so 42.6 breaches of the 99% VaR are expected.
* **Tests:**
  * Kupiec: is the breach count right?
  * Christoffersen: do breaches cluster?
  * Basel traffic light: on rolling 250 days, red means 10+ breaches.
  * Acerbi-Szekely Z2: for ES 97.5%, with the p-value simulated from each model.
  * FZ0: a joint VaR/ES score, where lower is better.

## Results: 3:2:1 crack

| Model | Long: breaches (exp. 43) | Kupiec p | Red days | ES Z2 p | Short: breaches | Kupiec p | ES Z2 p |
|---|---|---|---|---|---|---|---|
| Historical sim | 60 | 0.01 | 5.0% | 0.00 | 73 | 0.00 | 0.00 |
| Normal | 76 | 0.00 | 14.3% | 0.00 | 103 | 0.00 | 0.00 |
| EWMA (0.94) | 55 | 0.07 | 0% | 0.20 | 79 | 0.00 | 0.00 |
| GARCH(1,1)-t | 35 | 0.23 | 0% | 0.82 | 47 | 0.51 | 0.15 |
| **Filtered HS** | **44** | **0.84** | **0%** | **0.65** | **46** | **0.61** | **0.15** |

* **FHS passes coverage, independence and the ES test in all six spread/position cases.** The one exception
  is the distillate short ES test, which it misses narrowly (p = 0.049). Full table: `results/stage2_backtests.csv`.
* **HS and normal fail everywhere.** A 1- to 2-year window reacts too slowly: after a calm year, the VaR is
  too low exactly when a crisis starts (2008, March 2020, 2022). That is why breaches cluster
  (Christoffersen p ≈ 0) and why HS spent 5 to 17% of days in the Basel red zone.
* **Short positions are harder.** EWMA passes for long 3:2:1 but fails for short, because upside spikes in
  cracks are sharper than the falls. A hedger that is short the crack needs a fatter right tail.
* **Roll noise hides model failure.** HS fed with the raw front-month series has 39 breaches and "passes"
  Kupiec (p = 0.52), but only because roll jumps inflate its VaR by 26% ($3.37 vs $2.67).
  It looks right for the wrong reason.

## Effect on the live dashboard

The dashboard keeps the plain 1-year HS numbers, since they're easy to read, and adds an FHS 99% VaR for the long and short
sides. FHS is re-fitted each day on the last 1,000 clean changes. On 15 Dec 2026, FHS gives $3.05/bbl for the 3:2:1, against $5.99 for HS.
The difference comes from realised vol: it has fallen from about $32 to $16/bbl annualised over the past two months, which FHS
picks up and a 1-year HS window does not.

Also fixed: the refresh that runs on every code push happens during US hours, and it was publishing Yahoo's intraday
bar as if it were a settlement. Rows dated today are now dropped before 15:30 New York time.
