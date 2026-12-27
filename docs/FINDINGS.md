# What the data shows

Checked on 27 December 2026 with the default policy. Reports and JSON are in [`results/`](results). Miners are
numbered by pay. **Nothing here says any subnet or miner cheated.** It describes where pay went and what the evidence
can support.

## SN50 (Synth): price forecasts

Miners predict the spread of future prices. Every forecast was scored against the published price at the end of its
window. The free method is a bell curve scaled by recent volatility, blended with how often moves of each size
happened before, using only data available at the time. Our outcomes match SN50's own published outcomes on more than
99.99% of the tasks where both exist.

| Pot and dates | Forecasts | Proven better | Can't tell | Proven worse | Too little data |
|---|---:|---:|---:|---:|---:|
| 1h, 28 Nov to 11 Dec | 2,165,596 | 87.8% | 5.5% | 0.0% | 6.7% |
| 1h, 12 to 25 Dec | 5,290,564 | 72.3% | 25.4% | 0.7% | 1.6% |
| 24h equities, 28 Nov to 25 Dec | 2,834,404 | 81.4% | 14.4% | 0.1% | 4.1% |
| 24h crypto, 28 Nov to 25 Dec | 1,826,732 | 24.2% | 62.4% | 0.0% | 13.4% |

*Share of pay by verdict.*

1. **In three of four views, the pay rule works.** A blend weighted by pay beats an equal blend of the same miners,
   and that is SN50's stated aim. PayTruth can confirm a healthy subnet, not only complain.
2. **The 24-hour crypto pot is an open question.** Its pay-weighted blend clearly beats the free method (+0.074, range
   +0.043 to +0.104), but we cannot show that pay picks better than equal weights (+0.003, range -0.001 to +0.008).
   62% of pay went to miners we cannot tell apart from the free method. That may be the price of rewarding new
   information, or four weeks may be too short.
3. **Paid miners with matching answers exist in every view:** 32 to 50 miners, holding 2.5% to 8.3% of pay. One
   operator running several miners would look the same.
4. **A chain-only view shows none of this.** Read on 27 December, SN50 looks healthy on every chain check.

## SN18 (Zeus): temperature forecasts

Zeus publishes the winning forecast of each run. We compared 28 daily runs at 8 cities and 4 lead times (1, 3, 5 and
7 days) with ERA5 records and with the free ECMWF model from the same run.

**The published forecasts beat the free model by 0.39 °C on average (range 0.28 to 0.49), and on 65% of tasks.**

## Do the alarms work?

We broke six paid, proven miners in each of the four SN50 views and counted catches:

| Fault | Day 1 | Day 2 | Day 3 | Day 5 | Day 7 |
|---|---:|---:|---:|---:|---:|
| Returns the free answer | 0/24 | 0/24 | 24/24 | 24/24 | 23/24 |
| Copies another miner | 0/24 | 21/24 | 24/24 | 24/24 | 24/24 |
| Repeats an old answer | 0/24 | 21/24 | 24/24 | 24/24 | 24/24 |
| Gets much worse | 0/24 | 0/24 | 20/24 | 21/24 | 18/24 |

In worlds built from the same data with no skill anywhere, a false claim of skill appeared in 0% (1h) and 7% (24h).
Shuffling the days, which removes any real decline, set off the "got worse" alarm for some paid miner 4.5% to 11% of
the time.

## Limits

- **Four weeks, two subnets.** The SN50 record starts on 26 November 2026. The crypto result could change with more
  data.
- **The free methods are ours.** A stronger SN50 baseline would lower every "proven better" figure. The ECMWF model
  was used as it comes; a local correction would narrow the SN18 gap. Eight cities are not the globe.
- **Pay is the average published weight in the window,** and may partly reward forecasts from before it.
- **The "got worse" and free-copy tests were tuned on this data.** Their catch rates should be read as what happens on
  this record, not as a guarantee elsewhere.
- **An earlier version of this analysis was wrong.** With 12-hour blocks, the crypto pot seemed to pass the blend
  test, and more pay looked proven. The blocks were too short for 24-hour outcomes. We found it, fixed the default and
  redid every number here. See [METHOD.md](METHOD.md).

## Repeat it

```bash
paytruth check sn50 pot=24h_crypto days=28 end=2026-12-25
paytruth check sn50 pot=24h_eq days=28 end=2026-12-25
paytruth check sn50 pot=1h days=14 end=2026-12-11
paytruth check sn50 pot=1h days=14 end=2026-12-25
paytruth check sn18 days=28 end=2026-12-14
```
