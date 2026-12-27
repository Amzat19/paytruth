# Writing an adapter

You only need one if your data is not already in a ledger file. An adapter is an object with a `summary`, an
`options` dictionary and a `load` method that returns a ledger:

```python
from paytruth.ledger import build


class MySubnet:
    summary = "SN99 house prices vs sale records"
    options = {"days": "how many days to check (default 30)"}

    def load(self, days="30"):
        rows = fetch_my_data(int(days))
        led = build(
            {
                "round": rows.task, "time": rows.asked_at, "miner": rows.hotkey,
                "score": rows.error, "baseline": rows.free_error,
                "output_id": rows.answer_hash,   # optional: a whole number, see ledger.output_id
                "stream": rows.city,             # optional: what counts as "the same question again"
            },
            higher_is_better=False,
            meta={"source": "SN99 house prices", "horizon_hours": 24, "baseline": "last sale nearby"},
        )
        return led.with_pay(pay_by_hotkey)


adapter = MySubnet()
```

Register it in your own package, with no change to PayTruth:

```toml
[project.entry-points."paytruth.adapters"]
sn99 = "my_package:adapter"
```

`paytruth adapters` now lists it and `paytruth check sn99 days=60` runs it.

| `meta` key | Effect |
|---|---|
| `horizon_hours` | How long until the outcome is known. Sets the block length. Always include it. |
| `score_kind` | `"log_prob"` adds the blend test, PT005 |
| `goal` | `"information"` lets PT005 decide in place of solo accuracy |
| `caution` | A "read this first" note shown on every report |
| `source`, `baseline`, `pay_source`, `unit` | Labels |

Three rules keep an adapter honest: the baseline may only use what was known when the task was asked, times are unix
seconds of the question and not the answer, and anything skipped should be counted, not hidden.
