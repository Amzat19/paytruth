# How it works

## 1. Score against something free

For every task, a miner's score is compared with the score of a free public method on the same task. The difference
is its **gain**. A miner that is right because the task was easy gains nothing.

## 2. Decide what is proven

Answers given close together are right or wrong together: one market jump hits a thousand forecasts at once.
Counting them as a thousand pieces of evidence would "prove" almost anything. So answers are grouped into blocks of
time, and uncertainty is measured between blocks (a block jackknife with a t-test).

**Block length is the setting that matters most.** The default is one day, or twice the outcome window when that is
longer. We learned this the hard way. The first version used 12-hour blocks for 24-hour forecasts. In simulated
subnets where nobody had any skill, it made at least one false claim about half the time:

| Outcome known after | 12h blocks | 24h | 48h | 72h |
|---|---:|---:|---:|---:|
| 1 hour | 4% | 5% | 4% | 5% |
| 24 hours | 48% | 17% | 8% | 6% |

*Share of skill-free worlds with any false claim, 14 days, 40 miners, 400 worlds. The target is 5%.*

That is why `--horizon` exists, and why a report says so when a ledger does not declare it.

With hundreds of miners tested at once, some look good by luck. Verdicts use the Benjamini-Hochberg correction, which
keeps the expected share of wrong claims at 5%. Each miner ends up **proven better**, **can't tell**, **proven worse**
or **too little data** (fewer than 6 blocks, or answers on under a quarter of tasks).

## 3. Join it to pay

The checks PT001 to PT004 ask where pay went and whether it did better than paying everyone the same. Some subnets
deliberately pay for *new information* and not for solo accuracy: a miner that is only decent alone can still improve
the blend. For those, set `goal = "information"`. PT005 then decides, and PT001 and PT004 can warn but not fail.

A ledger with one answer per task (SN18 publishes only the winner) cannot say who deserved pay. Then PayTruth judges
only what was served.

## 4. Look for ways to be paid without working

- **Clones (PT006):** identical answers to the same task, on more than half the tasks.
- **Stuck (PT007):** the same answer as last time in the same series.
- **Broken (PT008):** a drop against the rest of the field. It tries several start dates and pays for each extra try
  with a stricter test.
- **Free copy (PT009):** real work lands above the free method on some tasks and below on others. A resold free
  answer stays close to it on *every* task, even though its average looks normal.

## 5. Test the tests

`paytruth drill` picks paid, proven miners from your real data, breaks their answers in four ways and records what is
noticed. It also builds 200 worlds where nobody has an edge, keeping how luck carries over from day to day, and
counts false claims. An alarm nobody has seen ring is not evidence.
