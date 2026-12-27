"""SN50 (Synth): probabilistic price forecasts, checked against the prices that happened.

Everything comes from the subnet's public S3 record: every miner's forecast (as counts of 1,000
simulated paths over 32 price-move bins), one-minute prices, and the pay of every epoch. No
account or key is needed. Outcomes and scores are recomputed here from the prices; the subnet's
own scores are not used.

Free baseline: a bell curve scaled by the last six hours of volatility, blended with how often
each move size occurred so far. It uses only outcomes known one minute before each round.
"""

from __future__ import annotations

import io
import math
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from ..fetch import NotPublished, cache_dir, cached, get, many
from ..ledger import Ledger, LedgerError

BUCKET = "https://sn50-validator-test-450480.s3.us-east-2.amazonaws.com/v1"
CRYPTO = ("BTC", "ETH", "SOL", "XRP", "HYPE")
EQUITY = ("XAU", "SP500", "NVDAX", "GOOGLX", "TSLAX", "AAPLX", "WTIOIL", "SPCX")
ASSETS = CRYPTO + EQUITY
THIN = ("HYPE", *EQUITY)  # settled on a five-minute median, as the subnet does
POTS = {
    "1h": ("1h", (5, 15, 30, 60), CRYPTO),
    "24h_crypto": ("24h", (5, 30, 180, 1440), CRYPTO),
    "24h_eq": ("24h", (5, 30, 180, 1440), EQUITY),
}
FIRST_DAY = datetime(2026, 11, 26, tzinfo=timezone.utc)
BINS = 32
PRIOR_ROUNDS = 100.0  # weight of the bell curve in the baseline


def bell_curve() -> np.ndarray:
    """Probability of each bin under a standard normal. Bins are 0.4 wide with open tails."""
    edges = [-math.inf, *(-6 + 0.4 * i for i in range(31)), math.inf]
    cdf = [0.5 * (1 + math.erf(x / math.sqrt(2))) for x in edges]
    p = np.diff(cdf) * 1000 + 0.5
    return p / p.sum()


def outcome_bin(p0: np.ndarray, p1: np.ndarray, sigma: np.ndarray, horizon_min: int) -> np.ndarray:
    """Which bin the real price move fell in; -1 when a price is missing."""
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.log(p1 / p0) / (sigma * math.sqrt(horizon_min / 60))
    k = np.clip(np.floor((z + 6) / 0.4 + 1e-9) + 1, 0, BINS - 1)
    return np.where(np.isfinite(z), k, -1).astype(int)


def climatology(time: np.ndarray, k: np.ndarray, horizon_min: int) -> np.ndarray:
    """Baseline log probability of outcome ``k`` for rounds of one asset, sorted by time.

    Row ``i`` only uses outcomes that were known a minute before round ``i`` started.
    """
    seen = np.zeros((k.size + 1, BINS))
    valid = k >= 0
    seen[1:][np.nonzero(valid)[0], k[valid]] = 1
    seen = np.cumsum(seen, 0)
    known = np.searchsorted(time + 60 * horizon_min, time - 60, side="right")
    counts = PRIOR_ROUNDS * bell_curve() + seen[known]
    q = counts[np.arange(k.size), np.maximum(k, 0)] / counts.sum(1)
    return np.where(valid, np.log(q), np.nan)


class Prices:
    """Minute grid of settlement prices for the days asked for."""

    def __init__(self, start: datetime, end: datetime):
        import pyarrow.parquet as pq

        self.t0 = int(start.timestamp()) // 60
        self.grid = np.full((len(ASSETS), int((end - start).total_seconds()) // 60), np.nan)
        folder = cache_dir("sn50", "prices")
        now = datetime.now(timezone.utc)
        hours = [start + timedelta(hours=i) for i in range(self.grid.shape[1] // 60)]

        def one(h: datetime) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
            small = folder / f"{h:%Y%m%d%H}.npz"
            if small.exists():
                with np.load(small) as z:
                    return z["a"], z["m"], z["p"]
            if h > now:
                return None
            try:
                raw = get(f"{BUCKET}/prices/date={h:%Y-%m-%d}/hour={h:%H}/prices.parquet")
            except NotPublished:
                return None
            t = pq.read_table(io.BytesIO(raw), columns=["asset", "grid_ts", "price"])
            d = t["asset"].combine_chunks().dictionary_encode()
            lookup = np.array([ASSETS.index(x) if x in ASSETS else -1 for x in d.dictionary.to_pylist()])
            a = lookup[d.indices.to_numpy()]
            m = t["grid_ts"].to_numpy() // 60
            _, i = np.unique(a * 10**9 + m, return_index=True)
            i = i[a[i] >= 0]
            out = a[i].astype(np.int8), m[i], t["price"].to_numpy()[i]
            if now - h > timedelta(hours=30):  # settled; keep only the distinct prices
                np.savez_compressed(small, a=out[0], m=out[1], p=out[2])
            return out

        for got in many(one, hours):
            if got is not None:
                a, m, p = got
                ok = (m >= self.t0) & (m < self.t0 + self.grid.shape[1])
                self.grid[a[ok], m[ok] - self.t0] = p[ok]
        thin = pq.read_table(
            cached(f"{BUCKET}/bx_pot_credit/px1m.parquet", cache_dir("sn50") / "px1m.parquet", max_age=6 * 3600)
        )
        names = thin["asset"].to_numpy(zero_copy_only=False)
        minute, close = thin["minute_ts"].to_numpy() // 60 - self.t0, thin["close"].to_numpy()
        for name in THIN:
            row = np.full(self.grid.shape[1] + 4, np.nan)
            w = (names == name) & (minute >= -2) & (minute < self.grid.shape[1] + 2)
            row[minute[w] + 2] = close[w]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # minutes with no trade at all
                med = np.nanmedian(np.lib.stride_tricks.sliding_window_view(row, 5), axis=1)
            self.grid[ASSETS.index(name)] = med

    def at(self, asset: np.ndarray, ts: np.ndarray) -> np.ndarray:
        m = ts // 60 - self.t0
        ok = (m >= 0) & (m < self.grid.shape[1])
        return np.where(ok, self.grid[asset, np.clip(m, 0, self.grid.shape[1] - 1)], np.nan)


def _day_file(comp: str, day: datetime):
    url = f"{BUCKET}/bx_pot_credit/binned/competition={comp}/date={day:%Y-%m-%d}/counts.parquet"
    return cached(url, cache_dir("sn50", "forecasts") / f"{comp}_{day:%Y-%m-%d}.parquet")


def read_counts(path: Any, horizons: tuple[int, ...], assets: tuple[str, ...], hotkey: str | None = None):
    """Asset index, start time, hotkey, sigma, n and the (rows, horizon, bin) counts of one day."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    cols = [f"h{h}_b{b:02d}" for h in horizons for b in range(BINS)]
    t = pq.read_table(path, columns=["asset", "start_time", "hotkey", "sigma", "n", *cols])
    import pyarrow as pa

    keep = pc.is_in(t["asset"], value_set=pa.array(assets))
    if hotkey is not None:
        keep = pc.and_(keep, pc.equal(t["hotkey"], hotkey))
    t = t.filter(keep)
    asset = np.array([ASSETS.index(x) for x in t["asset"].to_pylist()], int)
    counts = np.stack([t[c].to_numpy() for c in cols], 1).astype(np.uint16) if t.num_rows else np.zeros((0, len(cols)), np.uint16)
    return (
        asset, t["start_time"].to_numpy(), t["hotkey"].to_numpy(zero_copy_only=False).astype("U48"),
        t["sigma"].to_numpy(), t["n"].to_numpy(), counts.reshape(-1, len(horizons), BINS),
    )


def log_prob(counts: np.ndarray, n: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Log probability a forecast gave to what happened. +1/2 per bin keeps it finite."""
    hit = np.take_along_axis(counts, np.maximum(k, 0)[..., None], 2)[..., 0]
    return np.where(k >= 0, np.log((hit + 0.5) / (n[:, None] + BINS / 2)), np.nan)


def _pay(pot: str, start: datetime, end: datetime) -> dict[str, float]:
    import pyarrow.parquet as pq

    path = cached(f"{BUCKET}/bx_pot_credit/epochs.parquet", cache_dir("sn50") / "epochs.parquet", max_age=3 * 3600)
    t = pq.read_table(path, columns=["at_utc", "hotkey", "pot", "contribution"], filters=[("pot", "=", pot)])
    at = t["at_utc"].to_numpy(zero_copy_only=False).astype("U19")
    w = (at >= f"{start:%Y-%m-%dT%H:%M:%S}") & (at < f"{end:%Y-%m-%dT%H:%M:%S}")
    hot, i = np.unique(t["hotkey"].to_numpy(zero_copy_only=False).astype("U48")[w], return_inverse=True)
    total = np.bincount(i, t["contribution"].to_numpy()[w]) if hot.size else np.zeros(0)
    return dict(zip(hot.tolist(), total.tolist(), strict=True))


def _day(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value
    try:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        raise LedgerError(f"{value!r} is not a date like 2026-12-20") from None


class SN50:
    name = "sn50"
    netuid = 50
    summary = "Synth price forecasts vs the prices that happened (public S3 record)"
    options = {
        "pot": "1h, 24h_crypto (default) or 24h_eq",
        "days": "how many days to check (default 28, or 14 for the 1h pot)",
        "end": "last day, YYYY-MM-DD (default: newest published)",
    }

    def load(self, pot: str = "24h_crypto", days: int | str | None = None, end: str | None = None) -> Ledger:
        if pot not in POTS:
            raise LedgerError(f"unknown pot {pot!r}; use {', '.join(POTS)}")
        comp, horizons, assets = POTS[pot]
        days = int((14 if pot == "1h" else 28) if days is None else days)
        if not 1 <= days <= 90:
            raise LedgerError("days must be between 1 and 90")
        last = _day(end) if end else self._newest(comp)
        first = last - timedelta(days=days - 1)
        if first < FIRST_DAY:
            raise LedgerError(f"the public record starts on {FIRST_DAY:%Y-%m-%d}; ask for fewer days")
        # The baseline may learn from every earlier published day, so it warms up from the start.
        prices = Prices(FIRST_DAY - timedelta(days=1), last + timedelta(days=2, hours=1))
        baseline = self._baseline(comp, horizons, assets, prices, last)
        wanted = [first + timedelta(days=i) for i in range(days)]

        def one(day: datetime):
            a, st, hk, sigma, n, c = read_counts(_day_file(comp, day), horizons, assets)
            k = np.stack([outcome_bin(prices.at(a, st), prices.at(a, st + 60 * h), sigma, h) for h in horizons], 1)
            fp = np.array([zlib.crc32(x) for x in c], np.int64)
            return a, st, hk, log_prob(c, n, k).astype(np.float32), fp

        with ThreadPoolExecutor(3) as pool:
            parts = list(pool.map(one, wanted))
        a, st, hk, lp, fp = (np.concatenate([p[i] for p in parts]) for i in range(5))
        H = len(horizons)
        base_key, base = baseline
        key = a.astype(np.int64) * 10**11 + st
        pos = np.searchsorted(base_key, key)
        if not np.array_equal(base_key[np.minimum(pos, base_key.size - 1)], key):
            raise LedgerError("a forecast refers to a round missing from the published round table")
        bl = base[pos]
        miners, mix = np.unique(hk, return_inverse=True)
        rkey, rix = np.unique(key, return_inverse=True)
        rix = (rix[:, None] * H + np.arange(H)).ravel()
        labels = np.array([f"{ASSETS[k // 10**11]}|{h}m|{k % 10**11}" for k in rkey.tolist() for h in horizons])
        score, bl = lp.ravel().astype(float), bl.ravel()
        ok = np.isfinite(score) & np.isfinite(bl)
        led = Ledger(
            rix[ok], np.repeat(mix, H)[ok], score[ok], bl[ok], np.repeat(fp, H)[ok],
            np.repeat(rkey % 10**11, H), labels, miners, np.zeros(miners.size),
            (rkey[:, None] // 10**11 * H + np.arange(H)).ravel(),
            {
                "source": f"SN50 {pot}", "netuid": 50, "score_kind": "log_prob", "horizon_hours": max(horizons) / 60, "goal": "information", "pot": pot,
                "first_day": f"{first:%Y-%m-%d}", "last_day": f"{last:%Y-%m-%d}",
                "dropped_rows": int((~ok).sum()), "pay_source": "average published epoch weight in the window",
                "baseline": "bell curve scaled by recent volatility, plus past move frequencies",
                "caution": "SN50 deliberately pays for information the public and other miners do not "
                "already have, not for solo accuracy. Low scores on PT001 and PT004 are questions "
                "about the pay rule, not evidence that anyone cheated. PT005 is the fairer test here.",
            },
        )
        return led.with_pay(_pay(pot, first, last + timedelta(days=1)))

    @staticmethod
    def _newest(comp: str) -> datetime:
        day = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        for back in range(1, 8):
            try:
                _day_file(comp, day - timedelta(days=back))
                return day - timedelta(days=back)
            except NotPublished:
                continue
        raise LedgerError("SN50 has published nothing in the last week")

    @staticmethod
    def _baseline(comp, horizons, assets, prices: Prices, last: datetime) -> tuple[np.ndarray, np.ndarray]:
        import pyarrow.parquet as pq

        path = cached(f"{BUCKET}/bx_pot_credit/rounds.parquet", cache_dir("sn50") / "rounds.parquet", max_age=3 * 3600)
        t = pq.read_table(path, columns=["competition", "asset", "start_time", "sigma"], filters=[("competition", "=", comp)])
        names, st, sg = t["asset"].to_pylist(), t["start_time"].to_numpy(), t["sigma"].to_numpy(zero_copy_only=False).astype(float)
        a = np.array([ASSETS.index(x) if x in assets else -1 for x in names])
        keep = (a >= 0) & (sg > 0) & (st < (last + timedelta(days=1)).timestamp())
        key = a[keep].astype(np.int64) * 10**11 + st[keep]
        order = np.argsort(key)
        key, a, st, sg = key[order], a[keep][order], st[keep][order], sg[keep][order]
        out = np.full((key.size, len(horizons)), np.nan)
        for h_ix, h in enumerate(horizons):
            k = outcome_bin(prices.at(a, st), prices.at(a, st + 60 * h), sg, h)
            for asset in np.unique(a):
                w = a == asset
                out[w, h_ix] = climatology(st[w], k[w], h)
        return key, out


ADAPTER = SN50()
