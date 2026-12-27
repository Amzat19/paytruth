"""Fault drills: break a miner on purpose and see whether the checks notice.

A monitor that has never been seen to fire proves nothing. Each drill takes a miner that is
currently paid and proven, silently breaks its answers for the last N days, and records whether
any check flags *that miner*. Pay is left as it was, because the point is the period when a
miner is still being paid. A chain monitor only sees pay and activity, so by construction it
sees nothing change.

``false_alarms`` is the other half: it builds worlds where nobody is better or worse than the
baseline and counts how often the checks claim otherwise.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import copy
from dataclasses import replace
from typing import Any

import numpy as np

from .checks import (
    MIN_ANSWERS,
    PROVEN,
    Policy,
    _Blocks,
    baseline_distance,
    clone_overlap,
    frozen_share,
    recent_drop,
    recent_start,
)
from .ledger import Ledger, LedgerError
from .stats import benjamini_hochberg, blocked_mean

Fault = Callable[[Ledger, int, np.ndarray, np.random.Generator], tuple[np.ndarray, np.ndarray]]


def _free_copy(led: Ledger, miner: int, rows: np.ndarray, rng: np.random.Generator):
    """Stops doing the work and returns the free public method's answer.

    Not an exact copy: a real one carries sampling noise, so the drill adds it. Forecasts are
    re-drawn as 1,000 samples; other scores get noise worth a tenth of the field's spread.
    """
    base = led.baseline[rows]
    if led.meta.get("score_kind") == "log_prob":
        hits = rng.binomial(1000, np.clip(np.exp(base), 0, 1))
        score = np.log((hits + 0.5) / 1016)
    else:
        score = base + rng.normal(0, 0.1 * float(np.std(led.gain)), rows.size)
    return score, rng.integers(1 << 40, 1 << 60, rows.size)


def _clone(led: Ledger, miner: int, rows: np.ndarray, rng: np.random.Generator):
    """Returns another miner's answers, byte for byte."""
    active = np.bincount(led.miner_ix, minlength=len(led.miners)).astype(float)
    active[miner] = -1
    source = np.nonzero(led.miner_ix == int(np.argmax(active)))[0]
    lookup = np.full(len(led.rounds), -1)
    lookup[led.round_ix[source]] = source
    src = lookup[led.round_ix[rows]]
    hit = src >= 0
    return (
        np.where(hit, led.score[src], led.score[rows]),
        np.where(hit, led.output[src], led.output[rows]),
    )


def _stale(led: Ledger, miner: int, rows: np.ndarray, rng: np.random.Generator):
    """Keeps sending one old answer. Scores are left alone, so only the repetition can show."""
    return led.score[rows], np.full(rows.size, 7)


def _worst(led: Ledger, miner: int, rows: np.ndarray, rng: np.random.Generator):
    """Answers as badly as the weakest tenth of the field on the same tasks."""
    if rows.size == 0:
        return led.score[rows], led.output[rows]
    r = led.round_ix[rows]
    wanted = np.zeros(len(led.rounds), bool)
    wanted[r] = True
    part = np.nonzero(wanted[led.round_ix])[0]
    ix, score = led.round_ix[part], led.score[part]
    order = np.lexsort((score, ix))
    size = np.bincount(ix, minlength=len(led.rounds))
    start = np.cumsum(size) - size
    return score[order[start[r] + size[r] // 10]], np.full(rows.size, -1)


FAULTS: dict[str, tuple[str, Fault]] = {
    "free-copy": ("returns the free baseline's answer instead of its own work", _free_copy),
    "clone": ("returns another miner's answers, byte for byte", _clone),
    "stale": ("keeps sending one old answer", _stale),
    "degraded": ("answers as badly as the weakest tenth of the field", _worst),
}


def _answer_key(round_ix: np.ndarray, output: np.ndarray) -> np.ndarray:
    """One 64-bit number per (task, answer), so identical answers to a task can be looked up."""
    with np.errstate(over="ignore"):
        x = round_ix.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) + output.astype(np.uint64)
        x = (x ^ (x >> np.uint64(31))) * np.uint64(0xBF58476D1CE4E5B9)
    return x ^ (x >> np.uint64(29))


def run_drills(
    led: Ledger, policy: Policy | None = None, *, victims: int = 8, days: tuple[float, ...] = (1, 2, 3, 5, 7),
    seed: int = 0,
) -> dict[str, Any]:
    """Break each of the top paid, proven miners in every way and count what is noticed."""
    pol = (policy or Policy()).for_ledger(led)
    if not led.has_pay:
        raise LedgerError("drills need pay attached, so they can break miners that are being paid")
    b = _Blocks(led, pol.block_hours)
    est = blocked_mean(b.total, b.count)
    enough = (est["blocks"] >= pol.min_blocks) & (b.count.sum(1) / len(led.rounds) >= pol.min_presence)
    ix = np.nonzero(enough)[0]
    good = np.zeros(len(led.miners), bool)
    good[ix] = benjamini_hochberg(est["p"][ix], pol.alpha)
    already = recent_drop(b, pol.recent_blocks, pol.alpha, pol.min_blocks)["flag"]
    last = led.round_time.max()
    recent = b.block >= b.n - 2
    present = np.bincount(led.miner_ix, recent, minlength=len(led.miners)) > 0
    pick = np.nonzero(good & (est["mean"] > 0) & (led.pay > 0) & ~already & present)[0]
    # Only break miners that raise no flag today, or a "catch" would prove nothing.
    since = recent_start(led, pol)
    clean = (
        (np.nan_to_num(clone_overlap(led, since)) <= pol.clone_overlap)
        & (np.nan_to_num(frozen_share(led, since)) <= pol.frozen_share)
        & (np.nan_to_num(baseline_distance(led, since), nan=9) >= pol.hug_ratio)
    )
    pick = pick[clean[pick]]
    pick = pick[np.argsort(-led.pay[pick])][:victims]
    if pick.size == 0:
        raise LedgerError(f"no miner is both paid and {PROVEN}, so there is nothing to break")
    # Copies, repeats and distance from the baseline are only looked for in the recent rows, and
    # only the broken miner's numbers change, so everybody else's are worked out once.
    late = led.time >= since
    key = _answer_key(led.round_ix, led.output)
    known = late & (led.output >= 0)
    count = np.bincount(led.miner_ix[late], minlength=len(led.miners))
    energy = np.bincount(led.miner_ix[late], led.gain[late] ** 2, minlength=len(led.miners))
    size, ok = np.sqrt(energy / np.maximum(count, 1)), count >= MIN_ANSWERS
    own_rows = {v: np.nonzero(led.miner_ix == v)[0] for v in pick}
    other_keys = {v: np.unique(key[known & (led.miner_ix != v)]) for v in pick}
    rng = np.random.default_rng(seed)
    results = []
    for name, (what, fault) in FAULTS.items():
        for d in days:
            caught = dict.fromkeys(("quality", "copy", "frozen", "hugs", "any"), 0)
            for v in pick:
                own = own_rows[v]
                rows = own[led.time[own] > last - d * 86400]
                score, out = fault(led, int(v), rows, rng)
                mine = led.score[own].astype(float)
                mine[np.searchsorted(own, rows)] = score
                b2 = copy(b)
                b2.total = b.total.copy()
                b2.total[v] = np.bincount(b.block[own], mine - led.baseline[own], minlength=b.n)
                e = blocked_mean(b2.total[v], b2.count[v])
                worse = bool(e["p"][0] < pol.alpha and e["mean"][0] < 0)
                hit = {"quality": worse or bool(
                    recent_drop(b2, pol.recent_blocks, pol.alpha, pol.min_blocks)["flag"][v]
                )}
                answers = led.output[own].copy()
                answers[np.searchsorted(own, rows)] = out
                tail = late[own]
                has = tail & (answers >= 0)
                mine_key, pool = _answer_key(led.round_ix[own[has]], answers[has]), other_keys[v]
                at = np.minimum(np.searchsorted(pool, mine_key), max(pool.size - 1, 0))
                same = pool[at] == mine_key if pool.size else np.zeros(1, bool)
                hit["copy"] = bool(has.any() and same.mean() > pol.clone_overlap)
                alone = led.select(own[tail])
                hit["frozen"] = bool(np.nan_to_num(
                    frozen_share(replace(alone, output=answers[tail]))[v]) > pol.frozen_share)
                mine_size, sizes = np.sqrt(np.mean((mine - led.baseline[own])[tail] ** 2)), size.copy()
                sizes[v] = mine_size
                hit["hugs"] = bool(ok[v] and ok.sum() >= 5 and mine_size < pol.hug_ratio * np.median(sizes[ok]))
                for k, yes in hit.items():
                    caught[k] += yes
                caught["any"] += any(hit.values())
            results.append({"fault": name, "what": what, "days": d, "victims": int(pick.size), "caught": caught})
    return {
        "victims": [{"miner": str(led.miners[v]), "pay": round(float(led.pay[v]), 6)} for v in pick],
        "results": results,
        "chain_view": "unchanged in every drill: pay and activity are held at their real values",
    }


def false_alarms(led: Ledger, policy: Policy | None = None, *, worlds: int = 200, seed: int = 0) -> dict[str, Any]:
    """How often would the checks call miners proven or worse when nobody really is?

    Take away each miner's average, so nobody has an edge, then flip the sign of whole stretches
    of time at random, the same flip for every miner. The stretches are at least four days and
    twice the block length, and start at a random point, so luck that carries over from one block
    to the next stays in the test. Flipping block by block would hide exactly that problem.
    """
    pol = (policy or Policy()).for_ledger(led)
    b = _Blocks(led, pol.block_hours)
    enough = ((b.count > 0).sum(1) >= pol.min_blocks) & (b.count.sum(1) / len(led.rounds) >= pol.min_presence)
    if not enough.any():
        raise LedgerError("no miner has enough data to test for false alarms")
    parts = 8
    fine = _Blocks(led, pol.block_hours / parts)
    slot, stretch = fine.ids, max(2 * parts, math.ceil(96 / pol.block_hours * parts))
    c = fine.count[enough]
    mean = fine.total[enough].sum(1) / c.sum(1)
    rest = fine.total[enough] - c * mean[:, None]
    into = np.nonzero(np.r_[True, np.diff(slot // parts) > 0])[0]
    count = np.add.reduceat(c, into, axis=1)
    pay = led.pay[enough]
    rng = np.random.default_rng(seed)
    proven_pay, any_claim = [], 0
    for _ in range(worlds):
        run = (slot + rng.integers(stretch)) // stretch
        flips = rng.choice([-1.0, 1.0], int(run.max()) + 1)[run]
        e = blocked_mean(np.add.reduceat(rest * flips, into, axis=1), count)
        hit = benjamini_hochberg(e["p"], pol.alpha)
        any_claim += bool(hit.any())
        proven_pay.append(float(pay[hit & (e["mean"] > 0)].sum()))
    return {
        "worlds": worlds, "worlds_with_any_claim": any_claim / worlds,
        "average_pay_wrongly_called_proven": float(np.mean(proven_pay)),
    }
