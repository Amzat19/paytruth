"""The ledger: one row per scored miner answer, plus who got paid.

This is the only data contract in PayTruth. Anything that can produce these columns can be
checked, whatever the subnet makes:

    round      id of the task (all miners answering the same task share it)
    time       unix seconds when the task was issued
    miner      hotkey, or any stable id
    score      how good the answer turned out, measured against the real outcome
    baseline   the score a free, public method would have got on the same task
    output_id  optional: a hash of the answer, used to spot copies and frozen miners
    stream     optional: which kind of task it was (an asset, a city). An answer only counts as
               "repeated" when it equals the miner's previous answer in the same stream

Scores are "higher is better" inside the ledger; loaders can flip error metrics.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED = ("round", "time", "miner", "score", "baseline")


class LedgerError(ValueError):
    """The input cannot be used. The message says what to fix."""


def output_id(output: bytes | str) -> int:
    """Stable 63-bit fingerprint of a miner's answer."""
    raw = output.encode() if isinstance(output, str) else bytes(output)
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "big") >> 1


@dataclass(frozen=True)
class Ledger:
    """Column store of scored answers. ``round_ix`` and ``miner_ix`` index the label arrays."""

    round_ix: np.ndarray
    miner_ix: np.ndarray
    score: np.ndarray
    baseline: np.ndarray
    output: np.ndarray  # -1 = unknown
    round_time: np.ndarray  # one per round
    rounds: np.ndarray  # labels
    miners: np.ndarray  # labels
    pay: np.ndarray  # share per miner, sums to 1 (all zeros = unknown)
    round_stream: np.ndarray  # one per round, integer codes
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def gain(self) -> np.ndarray:
        """How much better than the free baseline each answer was."""
        return self.score - self.baseline

    @property
    def time(self) -> np.ndarray:
        return self.round_time[self.round_ix]

    @property
    def has_pay(self) -> bool:
        return bool(self.pay.sum() > 0)

    def __len__(self) -> int:
        return int(self.score.size)

    def with_pay(self, pay: Mapping[str, float]) -> Ledger:
        """Attach pay. Miners that were paid but never answered are kept, with no rows."""
        clean: dict[str, float] = {}
        for k, v in pay.items():
            v = float(v)
            if not np.isfinite(v) or v < 0:
                raise LedgerError(f"pay for {k!r} is {v}; it must be a number >= 0")
            if v > 0:
                clean[str(k)] = v
        total = sum(clean.values())
        if total <= 0:
            raise LedgerError("pay is empty or all zero; nobody was paid in this window")
        known = {str(m): i for i, m in enumerate(self.miners)}
        silent = [m for m in clean if m not in known]
        miners = np.array([str(m) for m in self.miners] + silent)
        shares = np.array([clean.get(m, 0.0) for m in miners]) / total
        return replace(self, miners=miners, pay=shares)

    def window(self, start: float | None = None, end: float | None = None) -> Ledger:
        """Rows whose round was issued in [start, end). Pay is kept as it is."""
        t = self.time
        keep = np.ones(len(self), bool)
        if start is not None:
            keep &= t >= start
        if end is not None:
            keep &= t < end
        return self.select(keep)

    def select(self, keep: np.ndarray) -> Ledger:
        used, inv = np.unique(self.round_ix[keep], return_inverse=True)
        return replace(
            self,
            round_ix=inv,
            miner_ix=self.miner_ix[keep],
            score=self.score[keep],
            baseline=self.baseline[keep],
            output=self.output[keep],
            round_time=self.round_time[used],
            rounds=self.rounds[used],
            round_stream=self.round_stream[used],
        )

    def anonymous(self) -> Ledger:
        """Replace miner ids with miner-001, miner-002... in order of pay, for sharing."""
        order = np.argsort(-self.pay, kind="stable")
        names = np.empty(len(self.miners), dtype="U12")
        names[order] = [f"miner-{i:03d}" for i in range(1, len(order) + 1)]
        return replace(self, miners=names)

    def save(self, path: str | Path) -> None:
        """Write a compact ``.npz`` snapshot (no pickles, safe to share)."""
        np.savez_compressed(
            path,
            round_ix=self.round_ix.astype(np.int32),
            miner_ix=self.miner_ix.astype(np.int32),
            score=self.score.astype(np.float32),
            baseline=self.baseline.astype(np.float32),
            output=self.output.astype(np.int64),
            round_time=self.round_time.astype(np.int64),
            rounds=self.rounds.astype(str),
            miners=self.miners.astype(str),
            pay=self.pay.astype(np.float64),
            round_stream=self.round_stream.astype(np.int32),
            meta=np.array(json.dumps(self.meta)),
        )


def build(
    rows: Mapping[str, Iterable[Any]],
    *,
    higher_is_better: bool = True,
    meta: dict[str, Any] | None = None,
) -> Ledger:
    """Build a ledger from columns, checking everything a bad export usually gets wrong."""
    missing = [c for c in REQUIRED if c not in rows]
    if missing:
        raise LedgerError(f"missing column(s): {', '.join(missing)}; need {', '.join(REQUIRED)}")
    rnd = np.asarray(list(rows["round"])).astype(str)
    miner = np.asarray(list(rows["miner"])).astype(str)
    if rnd.size == 0:
        raise LedgerError("the ledger has no rows")
    try:
        time = np.asarray(list(rows["time"]), float)
        score = np.asarray(list(rows["score"]), float)
        base = np.asarray(list(rows["baseline"]), float)
    except (TypeError, ValueError) as e:
        raise LedgerError(f"time, score and baseline must be numbers: {e}") from None
    if len({x.size for x in (rnd, miner, time, score, base)}) != 1:
        raise LedgerError("columns have different lengths")
    if not np.isfinite(time).all():
        raise LedgerError("time has missing values; use unix seconds")
    if np.nanmax(time) > 1e11:
        raise LedgerError("time looks like milliseconds; use unix seconds")
    out = rows.get("output_id")
    output = np.full(rnd.size, -1, np.int64)
    if out is not None:
        vals = list(out)
        output = np.array(
            [
                -1 if v in (None, "") else (v if isinstance(v, (int, np.integer)) else output_id(str(v)))
                for v in vals
            ],
            np.int64,
        )
    if not higher_is_better:
        score, base = -score, -base
    ok = np.isfinite(score) & np.isfinite(base)
    dropped = int((~ok).sum())
    if not ok.any():
        raise LedgerError("no row has both a score and a baseline")
    rounds, first, rix = np.unique(rnd, return_index=True, return_inverse=True)
    if np.any(time != time[first][rix]):
        bad = rounds[rix[np.nonzero(time != time[first][rix])[0][0]]]
        raise LedgerError(f"round {bad!r} appears with more than one time")
    names = rows.get("stream")
    stream = np.zeros(rnd.size, int)
    if names is not None:
        stream = np.unique(np.asarray([str(x) for x in names]), return_inverse=True)[1]
    miners, mix = np.unique(miner, return_inverse=True)
    pair = rix.astype(np.int64) * len(miners) + mix
    if np.unique(pair).size != pair.size:
        u, c = np.unique(pair, return_counts=True)
        r, m = divmod(int(u[c > 1][0]), len(miners))
        raise LedgerError(f"miner {miners[m]!r} has more than one row for round {rounds[r]!r}")
    led = Ledger(
        rix[ok], mix[ok], score[ok], base[ok], output[ok],
        time[first], rounds, miners, np.zeros(len(miners)), stream[first], dict(meta or {}),
    )
    led.meta["dropped_rows"] = dropped
    return led


def load(path: str | Path, *, higher_is_better: bool = True) -> Ledger:
    """Read a ``.jsonl``, ``.csv`` or ``.npz`` ledger."""
    p = Path(path)
    if not p.exists():
        raise LedgerError(f"no such file: {p}")
    if p.suffix == ".npz":
        try:
            with np.load(p, allow_pickle=False) as z:
                d = {k: z[k] for k in z.files}
            return Ledger(
                d["round_ix"], d["miner_ix"], d["score"].astype(float), d["baseline"].astype(float),
                d["output"], d["round_time"], d["rounds"], d["miners"], d["pay"],
                d["round_stream"], json.loads(str(d["meta"])),
            )
        except (KeyError, ValueError, OSError) as e:
            raise LedgerError(f"{p} is not a PayTruth snapshot: {e}") from None
    records: list[dict[str, Any]] = []
    if p.suffix == ".csv":
        with p.open(newline="", encoding="utf-8-sig") as f:
            records = list(csv.DictReader(f))
    else:
        with p.open(encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        raise LedgerError(f"{p}, line {i}: not valid JSON ({e.msg})") from None
    if not records:
        raise LedgerError(f"{p} has no rows")
    cols: dict[str, list[Any]] = {}
    for c in REQUIRED:
        absent = next((i for i, r in enumerate(records, 1) if c not in r), None)
        if absent is not None:
            raise LedgerError(f"{p}: row {absent} has no {c!r}")
        cols[c] = [r[c] if r[c] not in (None, "") else "nan" for r in records]
    for c in ("output_id", "stream"):
        if any(c in r for r in records):
            cols[c] = [r.get(c) for r in records]
    return build(cols, higher_is_better=higher_is_better, meta={"source": p.name})


def load_pay(path: str | Path) -> dict[str, float]:
    """Read pay as ``{"miner": share}`` JSON, or CSV with ``miner,share`` columns."""
    p = Path(path)
    if not p.exists():
        raise LedgerError(f"no such file: {p}")
    try:
        if p.suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            return {str(k): float(v) for k, v in data.items()}
        with p.open(newline="", encoding="utf-8-sig") as f:
            return {r["miner"]: float(r["share"]) for r in csv.DictReader(f)}
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise LedgerError(f"{p}: expected miner and share values ({e})") from None


class Recorder:
    """Append scored answers from inside a validator. One line per miner per round.

    >>> rec = Recorder("ledger.jsonl")                                      # doctest: +SKIP
    >>> rec.log(round=rid, time=t, miner=hotkey, score=s, baseline=b, output=raw)  # doctest: +SKIP
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self, *, round: Any, time: float, miner: str, score: float, baseline: float,
        output: bytes | str | None = None, stream: str | None = None,
    ) -> None:
        row = {
            "round": str(round), "time": float(time), "miner": str(miner),
            "score": float(score), "baseline": float(baseline),
        }
        if output is not None:
            row["output_id"] = output_id(output)
        if stream is not None:
            row["stream"] = str(stream)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
