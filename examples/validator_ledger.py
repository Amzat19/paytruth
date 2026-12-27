"""How a validator keeps a PayTruth ledger. Run it: python examples/validator_ledger.py

This toy subnet asks miners for a number whose true value is known an hour later. Your subnet
already does the two steps marked below; the only new line is ``ledger.log(...)``.
"""

import json
import random
import sys
from pathlib import Path

from paytruth.ledger import Recorder


def main(folder: str = "out") -> None:
    rng = random.Random(7)
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ledger.jsonl").unlink(missing_ok=True)
    ledger = Recorder(out / "ledger.jsonl")
    # How far each miner's answers usually are from the truth. The free method is off by 1.0.
    miners = {"careful": 0.6, "decent": 0.8, "average": 1.0, "lucky-looking": 1.0, "sloppy": 1.4}

    for task in range(21 * 24):
        asked_at = 1_796_000_000 + task * 3600
        truth = rng.gauss(0, 5)
        free_answer = truth + rng.gauss(0, 1.0)
        for name, error in miners.items():
            answer = truth + rng.gauss(0, error)  # your subnet: query the miner
            score = -abs(answer - truth)  # your subnet: score it once the truth is known
            ledger.log(
                round=task, time=asked_at, miner=name, score=score,
                baseline=-abs(free_answer - truth), output=f"{answer:.6f}",
            )

    # Normally you would use --pay chain:NETUID. Here most pay goes to a miner with no edge.
    pay = {"careful": 0.15, "decent": 0.15, "average": 0.05, "lucky-looking": 0.60, "sloppy": 0.05}
    (out / "pay.json").write_text(json.dumps(pay))
    print(f"wrote {out / 'ledger.jsonl'} and {out / 'pay.json'}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
