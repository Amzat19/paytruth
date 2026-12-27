"""The checks. Each one answers a question a chain monitor cannot.

Every check returns a status:
    pass     the evidence supports it
    warn     worth a look, or the evidence is thin
    fail     the evidence is against it, beyond what chance explains
    unknown  not enough data; never reported as a pass
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .ledger import Ledger, LedgerError
from .stats import benjamini_hochberg, blocked_mean, spearman, t_critical, t_two_sided_p

PROVEN, UNPROVEN, WORSE, THIN = "proven", "unproven", "worse", "thin"

MIN_ANSWERS = 30  # fewer than this and closeness to the baseline is not judged


@dataclass(frozen=True)
class Policy:
    """Thresholds. Every one can be set in ``paytruth.toml``."""

    goal: str = "auto"  # "accuracy", "information", or "auto": whatever the ledger declares
    alpha: float = 0.05
    block_hours: float = 0.0  # 0 picks a day, or twice the outcome window if that is longer
    min_blocks: int = 6
    min_presence: float = 0.25
    proven_pay_warn: float = 0.70
    proven_pay_fail: float = 0.50
    worse_pay_warn: float = 0.01
    worse_pay_fail: float = 0.05
    clone_overlap: float = 0.50
    clone_pay_warn: float = 0.02
    clone_pay_fail: float = 0.10
    frozen_share: float = 0.50
    recent_hours: float = 72.0
    broken_pay_warn: float = 0.02
    broken_pay_fail: float = 0.10
    hug_ratio: float = 0.55
    hug_pay_warn: float = 0.02
    hug_pay_fail: float = 0.10

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Policy:
        known = Policy.__dataclass_fields__
        bad = sorted(set(d) - set(known))
        if bad:
            raise LedgerError(f"unknown policy setting(s): {', '.join(bad)}")
        for k, v in d.items():
            if k != "goal" and (isinstance(v, bool) or not isinstance(v, (int, float))):
                raise LedgerError(f"policy setting {k} must be a number")
        p = Policy(**d)
        if p.goal not in ("auto", "accuracy", "information"):
            raise LedgerError('goal must be "auto", "accuracy" or "information"')
        if not 0 < p.alpha < 0.5:
            raise LedgerError("alpha must be between 0 and 0.5")
        if p.block_hours < 0 or p.min_blocks < 3 or p.recent_hours <= 0:
            raise LedgerError("need block_hours >= 0, min_blocks >= 3 and recent_hours > 0")
        return p

    def for_ledger(self, led: Ledger) -> Policy:
        """Fill in the block length.

        Answers whose outcomes overlap in time are right or wrong together. A block must be long
        enough that neighbouring blocks share little, or the intervals come out too narrow.
        """
        if self.block_hours:
            return self
        return replace(self, block_hours=max(24.0, 2 * float(led.meta.get("horizon_hours", 0))))

    @property
    def recent_blocks(self) -> int:
        return max(2, math.ceil(self.recent_hours / self.block_hours))


@dataclass
class Check:
    id: str
    title: str
    status: str
    detail: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class Report:
    checks: list[Check]
    miners: list[dict[str, Any]]
    summary: dict[str, Any]
    policy: dict[str, Any]
    meta: dict[str, Any]

    @property
    def status(self) -> str:
        got = {c.status for c in self.checks}
        # Without a verdict on where most pay went, a warning elsewhere must not read as "mostly fine".
        if "fail" not in got and any(c.id == "PT001" and c.status == "unknown" for c in self.checks):
            return "unknown"
        return next((s for s in ("fail", "warn", "unknown") if s in got), "pass")

    def check(self, id: str) -> Check:
        return next(c for c in self.checks if c.id == id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "paytruth-report/1", "status": self.status, "summary": self.summary,
            "checks": [asdict(c) for c in self.checks], "miners": self.miners,
            "policy": self.policy, "meta": self.meta,
        }


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _grade(x: float, warn: float, fail: float) -> str:
    return "fail" if x > fail else "warn" if x > warn else "pass"


class _Blocks:
    """Sums per (miner, time block), the raw material for every estimate."""

    def __init__(self, led: Ledger, hours: float):
        t = led.round_time
        self.size = size = hours * 3600.0
        grid = min(size, 86400.0)
        self.origin = np.floor(t.min() / grid) * grid
        raw = np.floor((t - self.origin) / size).astype(int)
        self.ids, self.round_block = np.unique(raw, return_inverse=True)
        self.n = len(self.ids)
        self.block = self.round_block[led.round_ix]
        shape = (len(led.miners), self.n)
        flat = led.miner_ix.astype(np.int64) * self.n + self.block
        self.count = np.bincount(flat, minlength=shape[0] * shape[1]).reshape(shape).astype(float)
        self.total = np.bincount(flat, led.gain, minlength=shape[0] * shape[1]).reshape(shape)


def _field_series(led: Ledger, b: _Blocks, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted average gain per round over the miners that answered it, summed per block."""
    n_rounds = len(led.rounds)
    wr = w[led.miner_ix]
    num = np.bincount(led.round_ix, wr * led.gain, minlength=n_rounds)
    den = np.bincount(led.round_ix, wr, minlength=n_rounds)
    ok = den > 0
    val = np.where(ok, num / np.where(ok, den, 1), 0.0)
    return (
        np.bincount(b.round_block, val, minlength=b.n),
        np.bincount(b.round_block, ok.astype(float), minlength=b.n),
    )


def _known(led: Ledger, since: float | None) -> np.ndarray:
    keep = led.output >= 0
    return keep if since is None else keep & (led.time >= since)


def clone_overlap(led: Ledger, since: float | None = None) -> np.ndarray:
    """Per miner: share of its answers that are identical to another miner's in the same round."""
    n = len(led.miners)
    known = _known(led, since)
    if not known.any():
        return np.full(n, np.nan)
    r, o, m = led.round_ix[known], led.output[known], led.miner_ix[known]
    order = np.lexsort((o, r))
    r, o, m = r[order], o[order], m[order]
    group = np.cumsum(np.r_[True, (r[1:] != r[:-1]) | (o[1:] != o[:-1])]) - 1
    shared = np.bincount(group)[group] > 1
    total = np.bincount(m, minlength=n)
    return np.where(total > 0, np.bincount(m, shared, minlength=n) / np.maximum(total, 1), np.nan)


def frozen_share(led: Ledger, since: float | None = None) -> np.ndarray:
    """Per miner: share of its answers that repeat its own previous answer in the same stream."""
    n = len(led.miners)
    known = _known(led, since)
    if not known.any():
        return np.full(n, np.nan)
    m, o = led.miner_ix[known], led.output[known]
    s = m.astype(np.int64) * (int(led.round_stream.max()) + 1) + led.round_stream[led.round_ix[known]]
    order = np.lexsort((led.time[known], s))
    s, o, m = s[order], o[order], m[order]
    follows = np.r_[False, s[1:] == s[:-1]]
    same = follows & np.r_[False, o[1:] == o[:-1]]
    total = np.bincount(m, follows, minlength=n)
    return np.where(total > 0, np.bincount(m, same, minlength=n) / np.maximum(total, 1), np.nan)


def recent_drop(b: _Blocks, recent: int, alpha: float, min_blocks: int) -> dict[str, np.ndarray]:
    """Did a miner get worse *relative to the field* lately?

    Each miner's gain is compared with the field's in the same block, which removes market-wide
    or task-wide difficulty. Then the latest blocks are tested against the earlier ones. The two
    periods share one noise estimate, since the question is whether anything changed at all, and
    two or three blocks alone say too little about noise.

    We do not know when a fault began, and a cut in the wrong place mixes bad blocks into the
    "before" side. So every cut from ``recent`` to twice that is tried, and each p-value is
    multiplied by the number of cuts to pay for the extra chances.
    """
    n = b.total.shape[0]
    p, drop, tested = np.ones(n), np.zeros(n), np.zeros(n, bool)
    cuts = range(recent, min(2 * recent, b.n - min_blocks) + 1)
    if cuts:
        seen = b.count > 0
        mean = np.where(seen, b.total / np.maximum(b.count, 1), np.nan)
        typical = np.array([np.median(c[k]) if k.any() else 0.0 for c, k in zip(mean.T, seen.T, strict=True)])
        rel = np.where(seen, mean - typical, 0.0)

        def part(sl: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            k, x = seen[:, sl], rel[:, sl]
            c = k.sum(1)
            m = x.sum(1) / np.maximum(c, 1)
            return c, m, (np.where(k, x - m[:, None], 0.0) ** 2).sum(1)

        best = np.zeros(n)
        for cut in cuts:
            cx, mx, qx = part(slice(None, -cut))
            cy, my, qy = part(slice(-cut, None))
            df = np.maximum(cx + cy - 2, 1)
            var = (qx + qy) / df * (1 / np.maximum(cx, 1) + 1 / np.maximum(cy, 1))
            ok = (cx >= min_blocks) & (cy >= 2)
            tested |= ok
            t = np.where(ok & (var > 0), (my - mx) / np.sqrt(np.where(var > 0, var, 1)), 0.0)
            for i in np.nonzero(np.abs(t) > np.abs(best))[0]:
                pi = min(1.0, len(cuts) * t_two_sided_p(t[i], int(df[i])))
                if pi <= p[i]:
                    p[i], drop[i], best[i] = pi, my[i] - mx[i], t[i]
    flag = np.zeros(n, bool)
    ix = np.nonzero(tested)[0]
    flag[ix] = benjamini_hochberg(p[ix], alpha)
    return {"p": p, "drop": drop, "flag": flag & (drop < 0), "tested": tested}


def recent_start(led: Ledger, pol: Policy) -> float:
    return float(led.round_time.max() - pol.recent_hours * 3600)


def baseline_distance(led: Ledger, since: float, min_answers: int = MIN_ANSWERS) -> np.ndarray:
    """How far each miner strays from the free baseline, relative to the typical miner.

    Real work lands above the baseline on some tasks and below it on others. A miner that just
    returns a free method's answer stays close to it on *every* task, so its average looks fine
    while this ratio collapses towards zero.
    """
    w = led.time >= since
    n = len(led.miners)
    count = np.bincount(led.miner_ix[w], minlength=n)
    size = np.sqrt(np.bincount(led.miner_ix[w], led.gain[w] ** 2, minlength=n) / np.maximum(count, 1))
    ok = count >= min_answers
    typical = np.median(size[ok]) if ok.any() else 0.0
    if ok.sum() < 5 or typical <= 0:
        return np.full(n, np.nan)
    return np.where(ok, size / typical, np.nan)


def repeats(led: Ledger, pol: Policy) -> tuple[np.ndarray, np.ndarray]:
    """Clone overlap and frozen share: the worse of the whole window and the recent blocks."""
    since = recent_start(led, pol)
    with np.errstate(invalid="ignore"):
        return (
            np.fmax(clone_overlap(led), clone_overlap(led, since)),
            np.fmax(frozen_share(led), frozen_share(led, since)),
        )


def _blend(led: Ledger, b: _Blocks, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Log score of the w-weighted mixture of miners, per round, summed per block."""
    n = len(led.rounds)
    wr = w[led.miner_ix]
    num = np.bincount(led.round_ix, wr * np.exp(led.score), minlength=n)
    den = np.bincount(led.round_ix, wr, minlength=n)
    base = np.zeros(n)
    base[led.round_ix] = led.baseline
    ok = (den > 0) & (num > 0)
    val = np.where(ok, np.log(np.where(ok, num / np.where(ok, den, 1), 1)) - base, 0.0)
    return val, ok


def _summary(led: Ledger, b: _Blocks, mode: str) -> dict[str, Any]:
    return {
        "mode": mode, "rounds": len(led.rounds), "answers": len(led),
        "miners": int((b.count.sum(1) > 0).sum()), "paid_miners": int((led.pay > 0).sum()),
        "time_blocks": b.n, "horizon_declared": "horizon_hours" in led.meta, "start": int(led.round_time.min()), "end": int(led.round_time.max()),
    }


def _served_only(led: Ledger, pol: Policy, b: _Blocks) -> Report:
    """Most tasks have one answer: we can judge what was served, but not who should be paid."""
    ones = np.ones(len(led.miners))
    est = blocked_mean(*_field_series(led, b, ones))
    half = float(est["se"][0]) * t_critical(max(float(est["df"][0]), 1), pol.alpha)
    m = float(est["mean"][0])
    better = float((led.gain > 0).mean())
    unit = f" ({led.meta['unit']})" if led.meta.get("unit") else ""
    check = Check(
        "PT003", "What the subnet serves beats the free baseline",
        "unknown" if b.n < pol.min_blocks else "pass" if m - half > 0 else "fail" if m + half < 0 else "warn",
        f"Served answers scored {m:+.4f}{unit} against the baseline ({100 * (1 - pol.alpha):g}% interval "
        f"{m - half:+.4f} to {m + half:+.4f}) and were better on {_pct(better)} of tasks.",
        {"mean": m, "low": m - half, "high": m + half, "better_share": better},
    )
    return Report([check], [], _summary(led, b, "served"), asdict(pol), dict(led.meta))


def evaluate(led: Ledger, policy: Policy | None = None) -> Report:
    """Run every check on a ledger that has pay attached."""
    pol = (policy or Policy()).for_ledger(led)
    b = _Blocks(led, pol.block_hours)
    if len(led) < 1.5 * len(led.rounds):
        return _served_only(led, pol, b)
    if not led.has_pay:
        raise LedgerError("no pay attached; pass --pay FILE or --pay chain:NETUID")
    pay = led.pay
    if not pay[np.unique(led.miner_ix)].any():
        raise LedgerError(
            "none of the paid miners has an answer in this ledger; the ledger's miner ids must match the pay "
            "(for --pay chain:NETUID they must be hotkeys)"
        )
    est = blocked_mean(b.total, b.count)
    presence = b.count.sum(1) / len(led.rounds)
    enough = (est["blocks"] >= pol.min_blocks) & (presence >= pol.min_presence)
    sig = np.zeros(len(led.miners), bool)
    ix = np.nonzero(enough)[0]
    sig[ix] = benjamini_hochberg(est["p"][ix], pol.alpha)
    verdict = np.where(
        ~enough, THIN, np.where(sig & (est["mean"] > 0), PROVEN, np.where(sig, WORSE, UNPROVEN))
    )
    share = {v: float(pay[verdict == v].sum()) for v in (PROVEN, UNPROVEN, WORSE, THIN)}
    checks: list[Check] = []
    short = b.n < pol.min_blocks

    # PT001 -----------------------------------------------------------------------------------
    s = share[PROVEN]
    status = "fail" if s < pol.proven_pay_fail else "warn" if s < pol.proven_pay_warn else "pass"
    if short or share[THIN] > 0.5:
        status = "unknown"
    checks.append(Check(
        "PT001", "Pay goes to miners proven to beat the free baseline", status,
        f"{_pct(s)} of pay went to miners proven better than the baseline; "
        f"{_pct(share[UNPROVEN])} to miners we cannot tell apart from it, "
        f"{_pct(share[WORSE])} to miners proven worse, {_pct(share[THIN])} to miners with too little data.",
        {"pay_share": share, "miners": {v: int((verdict == v).sum()) for v in share}},
    ))
    # PT002 -----------------------------------------------------------------------------------
    checks.append(Check(
        "PT002", "No pay for miners proven worse than free",
        "unknown" if short or share[THIN] > 0.5 else _grade(share[WORSE], pol.worse_pay_warn, pol.worse_pay_fail),
        f"{_pct(share[WORSE])} of pay went to {int(((verdict == WORSE) & (pay > 0)).sum())} "
        "miner(s) whose answers were proven worse than the free baseline.",
    ))
    # PT003, PT004 ----------------------------------------------------------------------------
    everyone = np.ones(len(led.miners))
    pt, pc = _field_series(led, b, pay)
    et, ec = _field_series(led, b, everyone)
    paid = blocked_mean(pt, pc)
    crit = t_critical(max(float(paid["df"][0]), 1), pol.alpha)

    def ci(e: dict[str, np.ndarray]) -> tuple[float, float, float]:
        m, h = float(e["mean"][0]), float(e["se"][0]) * crit
        return m, m - h, m + h

    m, lo, hi = ci(paid)
    checks.append(Check(
        "PT003", "What the subnet pays for beats the free baseline",
        "unknown" if short else "pass" if lo > 0 else "fail" if hi < 0 else "warn",
        f"The average answer, weighted by pay, scored {m:+.4f} against the baseline "
        f"({100 * (1 - pol.alpha):g}% interval {lo:+.4f} to {hi:+.4f}).",
        {"mean": m, "low": lo, "high": hi},
    ))
    both = (pc > 0) & (ec > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = np.where(both, pt / np.where(pc > 0, pc, 1) - et / np.where(ec > 0, ec, 1), 0.0) * pc
    m, lo, hi = ci(blocked_mean(diff, np.where(both, pc, 0)))
    checks.append(Check(
        "PT004", "Pay picks better answers than paying everyone equally",
        "unknown" if short else "pass" if lo > 0 else "fail" if hi < 0 else "warn",
        f"Weighting by pay changed the average score by {m:+.4f} compared with equal weights "
        f"(interval {lo:+.4f} to {hi:+.4f}).",
        {"mean": m, "low": lo, "high": hi},
    ))
    # PT005 -----------------------------------------------------------------------------------
    if led.meta.get("score_kind") == "log_prob":
        pv, pok = _blend(led, b, pay)
        ev, eok = _blend(led, b, everyone)
        ok = pok & eok

        def per_block(v: np.ndarray) -> dict[str, np.ndarray]:
            return blocked_mean(
                np.bincount(b.round_block, np.where(ok, v, 0), minlength=b.n),
                np.bincount(b.round_block, ok.astype(float), minlength=b.n),
            )

        m, lo, hi = ci(per_block(pv))
        d, dlo, dhi = ci(per_block(pv - ev))
        checks.append(Check(
            "PT005", "Blending answers by pay beats blending them equally",
            "unknown" if short else "pass" if dlo > 0 else "fail" if dhi < 0 else "warn",
            f"The pay-weighted blend scored {m:+.4f} against the baseline (interval {lo:+.4f} to "
            f"{hi:+.4f}) and {d:+.4f} against an equal blend of the same miners "
            f"(interval {dlo:+.4f} to {dhi:+.4f}). This is the fair test for subnets that pay for "
            "new information rather than solo accuracy.",
            {"mean": m, "low": lo, "high": hi, "vs_equal": d, "vs_equal_low": dlo, "vs_equal_high": dhi},
        ))
        # A subnet that pays for new information is judged on the blend. Solo accuracy is still
        # reported, but unless the blend test fails too, it cannot fail the subnet by itself.
        goal = led.meta.get("goal", "accuracy") if pol.goal == "auto" else pol.goal
        if goal == "information" and checks[-1].status in ("pass", "warn"):
            for c in checks:
                if c.id in ("PT001", "PT004") and c.status == "fail":
                    c.status = "warn"
                    c.detail += " A warning, not a failure: this subnet pays for new information, so PT005 decides."
    # PT006, PT007 ----------------------------------------------------------------------------
    clones, frozen = repeats(led, pol)
    if np.isfinite(clones).any():
        is_clone = np.nan_to_num(clones) > pol.clone_overlap
        cs = float(pay[is_clone].sum())
        checks.append(Check(
            "PT006", "Paid answers are independent",
            _grade(cs, pol.clone_pay_warn, pol.clone_pay_fail),
            f"{int(is_clone.sum())} miner(s) gave answers identical to another miner's in most "
            f"rounds; they received {_pct(cs)} of pay.",
            {"pay_share": cs, "miners": int(is_clone.sum())},
        ))
        is_frozen = np.nan_to_num(frozen) > pol.frozen_share
        fs = float(pay[is_frozen].sum())
        checks.append(Check(
            "PT007", "Paid answers respond to the task",
            _grade(fs, pol.clone_pay_warn, pol.clone_pay_fail),
            f"{int(is_frozen.sum())} miner(s) mostly repeated their own previous answer; "
            f"they received {_pct(fs)} of pay.",
            {"pay_share": fs, "miners": int(is_frozen.sum())},
        ))
    # PT008 -----------------------------------------------------------------------------------
    rd = recent_drop(b, pol.recent_blocks, pol.alpha, pol.min_blocks)
    bs = float(pay[rd["flag"]].sum())
    when = datetime.fromtimestamp(recent_start(led, pol), timezone.utc).strftime("%d %b %H:%M UTC")
    checks.append(Check(
        "PT008", "No paid miner has quietly broken",
        "unknown" if not rd["tested"].any() else _grade(bs, pol.broken_pay_warn, pol.broken_pay_fail),
        f"{int(rd['flag'].sum())} miner(s) got clearly worse than the field in the last "
        f"{2 * pol.recent_blocks * pol.block_hours / 24:g} days; they hold {_pct(bs)} of pay.",
        {"pay_share": bs, "miners": int(rd["flag"].sum())},
    ))

    # PT009 -----------------------------------------------------------------------------------
    dist = baseline_distance(led, recent_start(led, pol))
    hugs = np.nan_to_num(dist, nan=9.0) < pol.hug_ratio
    hs = float(pay[hugs].sum())
    checks.append(Check(
        "PT009", "Paid miners add something of their own",
        "unknown" if not np.isfinite(dist).any() else _grade(hs, pol.hug_pay_warn, pol.hug_pay_fail),
        f"{int(hugs.sum())} miner(s) barely differed from the free baseline on any task since "
        f"{when}, as a copy of it would; they hold {_pct(hs)} of pay.",
        {"pay_share": hs, "miners": int(hugs.sum())},
    ))

    crits = {int(d): t_critical(max(int(d), 1), pol.alpha) for d in np.unique(est["df"])}
    rows = []
    for i in np.argsort(-pay, kind="stable"):
        if pay[i] <= 0 and b.count[i].sum() == 0:
            continue
        seen = est["n"][i] > 0
        half = est["se"][i] * crits[int(est["df"][i])] if est["blocks"][i] > 1 else float("nan")
        rows.append({
            "miner": str(led.miners[i]), "pay": round(float(pay[i]), 6), "verdict": str(verdict[i]),
            "gain": _num(est["mean"][i] if seen else np.nan), "low": _num(est["mean"][i] - half),
            "high": _num(est["mean"][i] + half), "answered": round(float(presence[i]), 4),
            "clone_overlap": _num(clones[i]), "frozen": _num(frozen[i]),
            "baseline_distance": _num(dist[i]), "broke_recently": bool(rd["flag"][i]),
        })
    active = enough & (pay > 0)
    summary = _summary(led, b, "field") | {
        "pay_share": {k: round(v, 6) for k, v in share.items()},
        "pay_vs_quality_rank_correlation": _num(spearman(pay[active], est["mean"][active])),
    }
    return Report(checks, rows, summary, asdict(pol), dict(led.meta))


def _num(x: float) -> float | None:
    return round(float(x), 6) if np.isfinite(x) else None
