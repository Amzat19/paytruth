# PayTruth

**Is your Bittensor subnet paying for answers that turned out to be right?**

A subnet pays miners for useful work. Existing monitors read the chain, so they can tell you that validators are awake
and miners are being paid. They cannot tell you whether the answers were any good. A miner can return a free public
forecast, copy its neighbour or quietly break, and every one of those screens stays green.

PayTruth joins four things that usually live apart: **what miners answered, what really happened, what they were paid,
and what a free public method would have said**. Then it gives a verdict you can put in CI.

[![Watch the two-minute demo](docs/demo.jpg)](https://github.com/Amzat19/paytruth/blob/main/docs/demo.mp4)

**[Watch the two-minute demo](https://github.com/Amzat19/paytruth/blob/main/docs/demo.mp4)** (narrated by a computer voice, with captions).

## Try it in a minute, offline

You need Python 3.11 or newer. No keys, no wallet, no account.

```bash
git clone https://github.com/Amzat19/paytruth && cd paytruth
python -m pip install .
paytruth check examples/sn50-24h-crypto.npz --html report.html
```

That checks 1.8 million real SN50 forecasts from 346 miners against the prices that followed. It writes this report:

![Report for SN50's 24-hour crypto pot](docs/report.png)

Then break some miners
on purpose and see what gets caught (about 30 seconds):

```bash
paytruth drill examples/sn50-24h-crypto.npz
```

```
Broke 6 paid, proven miners on purpose. Caught, by days since the fault began:

  fault            1d     2d     3d     5d     7d   what it does
  free-copy       0/6    0/6    6/6    6/6    6/6   returns the free baseline's answer instead of its own work
  clone           0/6    4/6    6/6    6/6    6/6   returns another miner's answers, byte for byte
  stale           0/6    4/6    6/6    6/6    6/6   keeps sending one old answer
  degraded        0/6    0/6    4/6    6/6    6/6   answers as badly as the weakest tenth of the field
```

## Use it on your own subnet

Your validator already scores answers. Add one line after scoring:

```python
from paytruth.ledger import Recorder

ledger = Recorder("ledger.jsonl")
ledger.log(round=task_id, time=asked_at, miner=hotkey, score=score, baseline=free_score, output=answer)
```

`baseline` is the score a free public method gets on the same task: last known value, an open model, a public API.
`output` is optional. Only a hash of it is stored, and it is what lets the copy and repeat checks work. Then:

```bash
paytruth check ledger.jsonl --pay chain:18 --horizon 24 --html report.html
```

- `--pay chain:NETUID` reads current pay from the public chain (add `:test` for testnet), or pass a JSON or CSV file.
- `--horizon` is how many hours pass before an answer can be judged. It matters: see [how it works](docs/METHOD.md).
- `--lower-is-better` if your scores are errors. `--anonymous` hides hotkeys in anything you share.

`python examples/validator_ledger.py` runs a toy validator end to end and shows a subnet that fails.

### In CI

```yaml
- uses: Amzat19/paytruth@main
  with:
    source: ledger.jsonl
    args: --pay chain:18 --horizon 24
```

The summary appears on the job page. Exit codes: `0` pass or warn, `1` fail, `2` bad input, `3` not enough data.
`--strict` also fails on warnings. Thresholds go in [`paytruth.toml`](examples/paytruth.toml).

### Subnets that work out of the box

```bash
python -m pip install ".[sn50]"
paytruth check sn50 pot=1h days=14      # Synth: price forecasts against real prices
paytruth check sn18 days=28             # Zeus: temperature forecasts against ERA5
```

These download public data, so the first SN50 run takes a minute or more; later runs use a local cache. A new subnet
is one small class, and it can live in your own package: [writing an adapter](docs/ADAPTERS.md).

## What it checks

| | Question | What it catches |
|---|---|---|
| PT001 | Does pay go to miners proven better than free? | Paying for luck |
| PT002 | Is anyone paid while proven worse than free? | Paying for harm |
| PT003 | Does what you pay for beat the free method? | A subnet a free tool could replace |
| PT004 | Does pay pick better answers than equal pay? | A scoring rule that adds nothing |
| PT005 | Does blending by pay beat blending equally? | The same, for subnets that buy new information |
| PT006 | Are paid answers independent? | Clones |
| PT007 | Do answers respond to the task? | Stuck miners |
| PT008 | Has a paid miner got worse lately? | Silent breakage |
| PT009 | Do paid miners stray from the free answer? | Resold public data |

Every verdict carries an uncertainty range, and "can't tell" is a real answer here. PayTruth will not turn thin
evidence into a pass or an accusation.

## What we found on real subnets

Four weeks of public data, 12.1 million scored SN50 forecasts and 896 SN18 forecasts. Full numbers and limits are in
[docs/FINDINGS.md](docs/FINDINGS.md).

| | Pay to miners proven better than free | Can't tell | Pay beats equal blend? |
|---|---:|---:|---|
| SN50, 1-hour, 28 Nov to 11 Dec | 87.8% | 5.5% | Yes |
| SN50, 1-hour, 12 to 25 Dec | 72.3% | 25.4% | Yes |
| SN50, 24-hour equities | 81.4% | 14.4% | Yes |
| SN50, 24-hour crypto | 24.2% | 62.4% | Can't tell |

SN18's published forecasts beat the free ECMWF model by 0.39 °C on average (95% range 0.28 to 0.49).

On the chain, SN50 is one healthy-looking subnet. These four rows are what that hides.

## Limits

- **It needs outcomes.** If nobody can ever say whether an answer was right, PayTruth cannot help.
- **It is not instant.** No drill was caught reliably on day one. Copies, clones and stuck miners were caught by day
  three in all 72 drills; slow degradation in 20 of 24.
- **The baseline is a choice.** A weak one flatters everyone. Use the best free method you know.
- **It never shows intent.** Identical answers can be one operator running several miners. Ask before accusing.
- **Your ledger is trusted.** PayTruth checks a validator's record; it does not prove the record is honest.

## How it differs

Chain dashboards and weight-copy detectors look at pay and activity. Hindsight (another entry in this hackathon) compares
SN18 forecasts with weather records and publishes the results. SN50 ships a backtester that scores one strategy.
PayTruth is a tool for any subnet with outcomes: it ties correctness to pay, compares with a free method, tests
its own alarms by breaking real miners, and runs in your CI.

## Safety

Read-only by design. The chain client can call three read methods and refuses anything else. There is no wallet
support, no key handling and no telemetry. Downloads go only to the public hosts named in the adapters.

## Development

```bash
python -m pip install -e ".[sn50,dev]"
ruff check . && pytest          # offline, about 15 seconds
pytest -m live                  # reads the public chain and SN50 bucket
```

On Windows, keep the folder path short: pyarrow can fail to load from very long paths.

## Licence and data

Code: [MIT](LICENSE). Data: SN50 public record (Synth); Zeus API forecasts (CC BY-SA 4.0), so
`examples/sn18-temperature.npz` is shared under that licence too; ERA5 (Copernicus Climate Change Service) and ECMWF
open data, through [Open-Meteo](https://open-meteo.com) (CC BY 4.0). Open-Meteo's free API is for non-commercial use.
The snapshots hold scores and answer fingerprints, not raw forecasts, and use numbers in place of hotkeys.
