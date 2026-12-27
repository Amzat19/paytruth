import numpy as np
import pytest

from paytruth.ledger import build

START = 1_797_033_600


def world(edges, *, days=14, per_day=48, noise=0.3, seed=0, pay=None, shock=0.0, fingerprints=True, miss=0.0):
    """A synthetic subnet where we decide how good each miner really is."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("round", "time", "miner", "score", "baseline", "output_id")}
    market = rng.normal(0, 1, days * 2) * shock
    for r in range(days * per_day):
        t = START + r * 86400 // per_day
        base = rng.normal(-2, 0.3)
        for m, e in enumerate(edges):
            if rng.random() < miss:
                continue
            cols["round"].append(f"r{r:05d}")
            cols["time"].append(t)
            cols["miner"].append(f"m{m:02d}")
            cols["score"].append(base + e + market[r * 2 // per_day] + rng.normal(0, noise))
            cols["baseline"].append(base)
            cols["output_id"].append(int(rng.integers(1, 1 << 60)))
    if not fingerprints:
        del cols["output_id"]
    led = build(cols)
    return led.with_pay({f"m{i:02d}": p for i, p in enumerate(pay or [1] * len(edges))})


@pytest.fixture(scope="session")
def good_world():
    return world([0.2] * 10)
