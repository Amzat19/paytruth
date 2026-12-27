"""SN18 (Zeus): two-metre temperature forecasts, checked against ERA5 weather records.

Zeus publishes its served forecasts a week late on Hugging Face, one 1.5 GB file per run. The
files are uncompressed, so this adapter reads only the four bytes it needs for each place and
lead time. Outcomes are ERA5 reanalysis and the free baseline is ECMWF's open IFS forecast from
the same run, both through Open-Meteo's keyless API (free for non-commercial use).

Limits: only the winning miner's file is published for each run, so this checks what customers
were served, not the whole field. Pay is a snapshot of today's on-chain incentive.
"""

from __future__ import annotations

import json
import re
import struct
import time as clock
import urllib.parse
from datetime import datetime, timedelta, timezone
from typing import Any

from ..chain import read_subnet
from ..fetch import FetchError, cache_dir, get, many
from ..ledger import Ledger, LedgerError, build

REPO = "orpheus-zeus/Zeus-API-forecasts"
TREE = f"https://huggingface.co/api/datasets/{REPO}/tree/main/2m_temperature"
FILE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
SHAPE = (361, 721, 1440)  # hour, latitude, longitude
PLACES = {
    "Lagos": (6.5, 3.5), "London": (51.5, 0.0), "New York": (40.75, -74.0), "Tokyo": (35.75, 139.75),
    "Sao Paulo": (-23.5, -46.75), "Delhi": (28.5, 77.25), "Sydney": (-33.75, 151.0), "Nairobi": (-1.25, 36.75),
}
LEADS = (24, 72, 120, 168)


def value_offset(size: int, hour: int, lat: float, lon: float) -> int:
    """Byte position of one grid value. The array is the last thing in the file."""
    n_h, n_lat, n_lon = SHAPE
    row = round((lat + 90) / 0.25)
    col = round((lon + 180) / 0.25) % n_lon
    return size - 4 * n_h * n_lat * n_lon + 4 * ((hour * n_lat + row) * n_lon + col)


def _open_meteo(host: str, path: str, **query: Any) -> list[dict[str, Any]]:
    lat, lon = zip(*PLACES.values(), strict=True)
    q = {
        "latitude": ",".join(map(str, lat)), "longitude": ",".join(map(str, lon)), "hourly": "temperature_2m",
        "elevation": ",".join(["nan"] * len(lat)), "cell_selection": "nearest", **query,
    }
    got = json.loads(get(f"https://{host}/v1/{path}?{urllib.parse.urlencode(q)}"))
    return got if isinstance(got, list) else [got]


def _series(block: dict[str, Any]) -> dict[str, float]:
    h = block["hourly"]
    return {t: v for t, v in zip(h["time"], h["temperature_2m"], strict=True) if v is not None}


class SN18:
    name = "sn18"
    netuid = 18
    summary = "Zeus temperature forecasts vs ERA5, with free ECMWF IFS as the baseline"
    options = {"days": "how many daily runs to check (default 28)", "end": "last run day, YYYY-MM-DD"}

    def load(self, days: int | str = 28, end: str | None = None) -> Ledger:
        days = int(days)
        if not 1 <= days <= 60:
            raise LedgerError("days must be between 1 and 60")
        # ERA5 appears about five days late, and the longest lead must have happened already.
        newest = datetime.now(timezone.utc) - timedelta(days=6, hours=max(LEADS))
        try:
            last = datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc) if end else newest
        except ValueError:
            raise LedgerError(f"{end!r} is not a date like 2026-12-10") from None
        last = min(last, newest).replace(hour=0, minute=0, second=0, microsecond=0)
        runs = [last - timedelta(days=i) for i in range(days)][::-1]
        folder = cache_dir("sn18")

        truth = [_series(b) for b in _open_meteo(
            "archive-api.open-meteo.com", "archive", models="era5", start_date=f"{runs[0]:%Y-%m-%d}",
            end_date=f"{last + timedelta(hours=max(LEADS)):%Y-%m-%d}",
        )]

        def one(run: datetime) -> dict[str, Any] | None:
            path = folder / f"{run:%Y%m%d%H}.json"
            if path.exists():
                return json.loads(path.read_text())
            try:
                tree = json.loads(get(f"{TREE}/{run:%Y%m%d%H}"))
                files = [f for f in tree if f["path"].endswith(".nc")]
                if not files:
                    return None
                f = min(files, key=lambda f: int(re.search(r"_rank_(\d+)", f["path"])[1]))
                free = _open_meteo(
                    "single-runs-api.open-meteo.com", "forecast", models="ecmwf_ifs025",
                    run=f"{run:%Y-%m-%dT%H:%M}", forecast_days=max(LEADS) // 24 + 1,
                )
            except FetchError:
                return None

            def value(job: tuple[int, tuple[float, float]]) -> float:
                at = value_offset(f["size"], job[0], *job[1])
                for attempt in range(4):
                    raw = get(FILE + urllib.parse.quote(f["path"]), headers={"Range": f"bytes={at}-{at + 3}"})
                    if len(raw) == 4:
                        return struct.unpack("<f", raw)[0] - 273.15
                    clock.sleep(attempt + 1)
                raise FetchError("the file host ignored a range request")

            jobs = [(h, p) for p in PLACES.values() for h in LEADS]
            out = {
                "miner": re.search(r"_miner_(\w+?)_rank_", f["path"])[1],
                "zeus": many(value, jobs, workers=8),
                "ifs": [_series(free[i]).get(f"{run + timedelta(hours=h):%Y-%m-%dT%H:%M}")
                        for i in range(len(PLACES)) for h in LEADS],
            }
            path.write_text(json.dumps(out))
            return out

        got = many(one, runs, workers=3)
        rows: dict[str, list[Any]] = {k: [] for k in ("round", "time", "miner", "score", "baseline", "stream")}
        for run, r in zip(runs, got, strict=True):
            if r is None:
                continue
            for j, (place, h) in enumerate((p, h) for p in PLACES for h in LEADS):
                real = truth[j // len(LEADS)].get(f"{run + timedelta(hours=h):%Y-%m-%dT%H:%M}")
                if real is None or r["ifs"][j] is None:
                    continue
                rows["round"].append(f"{place}|{h}h|{run:%Y%m%d%H}")
                rows["time"].append(run.timestamp())
                rows["miner"].append(r["miner"])
                rows["score"].append(abs(r["zeus"][j] - real))
                rows["baseline"].append(abs(r["ifs"][j] - real))
                rows["stream"].append(f"{place}|{h}")
        if not rows["round"]:
            raise LedgerError("no SN18 run in this window has both a published forecast and an outcome")
        led = build(rows, higher_is_better=False, meta={
            "source": "SN18 2m temperature", "unit": "degrees C less error",
            # Weather errors carry over for a few days, so blocks are three days long.
            "horizon_hours": 36, "netuid": 18, "score_kind": "negative absolute error, degrees C",
            "first_day": f"{runs[0]:%Y-%m-%d}", "last_day": f"{runs[-1]:%Y-%m-%d}",
            "runs_found": sum(r is not None for r in got), "pay_source": "on-chain incentive when this was run",
            "baseline": "ECMWF IFS 0.25 degree open forecast, same run",
            "caution": "Only the winning miner's forecast is published for each run, so this judges what customers "
            "were served, not how pay is split between miners. The free forecast is used as it comes, with no local "
            "correction, which would narrow the gap. Eight places are a sample, not the whole globe.",
        })
        return led.with_pay(read_subnet(18).pay)


ADAPTER = SN18()
