# 1. Data and roll handling

## Data

| Series | Source | Range | Use |
|---|---|---|---|
| WTI, RBOB, HO front month (CL=F, RB=F, HO=F) | Yahoo Finance, daily settlement | 2006-01-03 to 2026-12-15 (5,270 days) | Main series: dashboard and all research stages |
| WTI, RBOB, HO contracts 1 and 2 | EIA NYMEX futures prices (RCLC1/2, EER_EPMRR_PE1/2, EER_EPD2F_PE1/2) | 2006-01-05 to 2024-04-05 (4,436 days) | Benchmark for roll handling |

EIA stopped publishing NYMEX futures prices after 5 April 2024, so it can only be used as a check.
On the days both sources cover, Yahoo's front month matches EIA contract 1 within 0.2% on 99.9% or more of days.
That means Yahoo rolls at contract expiry, as the calendar below assumes.

Snapshots are saved in `data/raw/` with the fetch date in the file name. The fetch day's own row is dropped
because it is an intraday price, not a settlement.

## The crack spreads

* 3:2:1 = [2 × RBOB + 1 × HO] × 42 − 3 × WTI, ÷ 3 ($/bbl). It is exactly ⅔ gasoline crack + ⅓ distillate crack.
* Gasoline crack = 42 × RBOB − WTI.
* Distillate crack = 42 × HO − WTI.

## Why rolls matter

A front-month series is not one contract. When the front contract expires, the series switches to the next
delivery month, which trades at a different price (contango or backwardation). That gap shows up as a one-day
"move" that nobody earned.

* RBOB and HO expire on the last business day of the month, so they roll on the 1st trading day of the month.
* WTI expires 3 business days before the 25th, so it rolls around the 20th.
* So a crack spread has two roll days a month: about 1 trading day in 10 (503 of 5,269 changes).
* Between the WTI roll and month end, the WTI front month is one delivery month later than RBOB and HO.

**78% of the 50 largest daily moves in the raw gasoline crack fall on roll days.** The calendar in
`src/crackmon/rolls.py` finds those days, and the clean series drops their changes.

## Three versions of the daily change (2006-01 to 2024-04, where all three exist)

| 3:2:1 crack, $/bbl | Raw front month | Roll days dropped | EIA same-month benchmark |
|---|---|---|---|
| Daily std | 1.69 | 1.07 | 0.95 |
| 1-day VaR 99% | 3.74 | 2.80 | 2.59 |
| 1-day ES 97.5% | 4.52 | 3.11 | 2.75 |
| Excess kurtosis | 461 | 8.6 | 6.2 |

* Raw data overstates the 99% VaR by 44% against the benchmark. Dropping roll days brings that to 8%.
* The remaining gap comes from the WTI/product month mismatch in the last third of each month.
* Correlation of clean vs benchmark daily changes: 0.92 (3:2:1).
* The benchmark rolls 5 trading days before WTI expiry and prices every leg in the same delivery month.
  That also avoids 20 April 2020, when the expiring May WTI contract settled at −$37.63 while the June
  contract was +$20.43. In the clean series, the two days touching the negative price are dropped.

## Effect on the live dashboard (as of 2026-12-15)

The dashboard now excludes roll days from its VaR, ES, volatility and correlation windows.
For the gasoline crack, the 1-day 99% VaR fell from $7.55 to $5.59/bbl.
The dashboard also shows the full 2006 to today history.

## Limits

* Dropping roll days removes about 10% of observations, and it removes them on a regular schedule.
  A real hedger rolls, so their P&L on those days is the change in the new contract, which we don't have after April 2024.
* The front-month month mismatch is reported, not fixed, after April 2024.
