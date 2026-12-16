# 3. Hedging a refinery's physical margin

## Question

A Gulf Coast refiner earns the physical crack: what it sells gasoline and diesel for on the Gulf Coast, minus
what it pays for crude. The liquid hedge is NYMEX futures, but those are NY Harbor RBOB and ULSD against WTI
Cushing. How much of the physical margin risk can those futures actually remove, and what hedge ratio works best?

## Data and setup

* **Physical margin:** EIA daily spot prices, 3 Jan 2006 to 8 Dec 2026 (Gulf Coast ULSD starts 14 Jun 2006).
  GC 3:2:1 = [2 × GC conventional gasoline + 1 × GC ULSD] × 42 − 3 × WTI Cushing, ÷ 3.
* **Hedge:** NYMEX front-month cracks, roll days dropped (note 1). The refiner, who is long the margin, *sells* the crack.
* **Horizon:** weekly changes, Friday to Friday, 1,068 weeks. Daily spot and futures prints are taken at
  slightly different times, and that noise would bias daily hedge ratios towards zero.
* **No look-ahead:** each week's hedge ratio uses only the previous 104 weeks. The out-of-sample test runs
  20 Jun 2008 to 4 Dec 2026 (964 weeks).

## How much of the physical margin do NY Harbor futures explain?

| Physical (Gulf Coast) | Futures (NY Harbor) | Correlation | R² | Beta |
|---|---|---|---|---|
| 3:2:1 | 3:2:1 | 0.64 | 0.41 | 1.15 |
| Gasoline | Gasoline (RBOB) | 0.58 | 0.33 | 1.17 |
| Distillate | ULSD | 0.81 | 0.66 | 1.04 |

Distillate hedges well. Gasoline doesn't: Gulf Coast conventional gasoline differs from NY Harbor RBOB
in grade, seasonal vapour-pressure specs and location, so it has its own shocks. The biggest was Hurricane Ike,
when Gulf Coast gasoline traded $69/bbl over New York on 15 Sep 2008.

## Results (out of sample, per barrel of margin)

| Strategy | Variance removed | Weekly 99% VaR | Weekly VaR, 1m bbl hedged |
|---|---|---|---|
| Unhedged | 0% | $11.41 | $11.4m |
| Crude only (buy WTI) | **−70%** | $16.06 | $16.1m |
| Naive 1:1, NYMEX 3:2:1 | 40% | $8.24 | $8.2m |
| Min-variance 3:2:1 (OLS) | 37% | $8.48 | $8.5m |
| Min-variance by leg (OLS) | 36% | $8.60 | $8.6m |
| **Robust min-variance 3:2:1 (Huber)** | **40%** | **$8.00** | **$8.0m** |

* **Hedging only the crude makes things worse.** A refiner's margin is long products and short crude.
  Locking only the crude cost leaves the full product price exposure, and it removes the natural offset
  between crude and product prices. Variance goes up 70%.
* **A crack hedge removes about 40% of the variance and 30% of the 99% VaR.** The other 60% is basis risk
  between Gulf Coast physical and NY Harbor futures, which no NYMEX contract can hedge.
* **OLS hedge ratios are fragile.** The two Hurricane Ike weeks (moves of $62 and $64/bbl) pushed the OLS ratio
  from 1.0 to over 2.0 for the next two years. The refiner then over-hedged, and the hedge *added* risk in
  2010 (−20%). A Huber regression down-weights those weeks, stays near 1.0, and is the best strategy overall.
  The textbook min-variance hedge only beats the naive 1:1 if it's estimated robustly.
* **Splitting into gasoline and distillate legs doesn't help out of sample.** The extra parameter adds estimation noise
  that outweighs the better fit.
* Hedge effectiveness varies a lot by year, from 23% in 2008 to 75% in 2017.

## Limits

* EIA spot prices are daily assessments, not the refiner's actual realised prices.
* Spot prices end on 8 Dec 2026 (EIA publishes weekly).
* The futures P&L skips roll days (about 10% of days), so weekly futures changes are slightly understated.
* No transaction costs, margining or liquidity limits.
