"""Read-only access to Bittensor chain state over public JSON-RPC. No SDK, wallet or key.

Only three read methods are ever sent (see ``READ_METHODS``); there is no code path here that
could sign or submit a transaction.
"""

from __future__ import annotations

import hashlib
import json
import struct
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import numpy as np

ENDPOINTS = {
    "finney": (
        "https://entrypoint-finney.opentensor.ai",
        "https://bittensor-finney.api.onfinality.io/public",
    ),
    "test": ("https://test.finney.opentensor.ai",),
}
READ_METHODS = frozenset({"chain_getHeader", "chain_getFinalizedHead", "state_queryStorageAt"})
MECH_STRIDE = 4096  # storage index = netuid + mechanism * 4096
_M = (1 << 64) - 1
_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


class ChainError(RuntimeError):
    """The chain could not be read."""


def xxh64(data: bytes, seed: int = 0) -> int:
    p1, p2, p3 = 0x9E3779B185EBCA87, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9
    p4, p5 = 0x85EBCA77C2B2AE63, 0x27D4EB2F165667C5

    def rotl(x: int, r: int) -> int:
        return ((x << r) | (x >> (64 - r))) & _M

    def step(acc: int, lane: int) -> int:
        return rotl((acc + lane * p2) & _M, 31) * p1 & _M

    n, i = len(data), 0
    if n >= 32:
        v = [(seed + p1 + p2) & _M, (seed + p2) & _M, seed, (seed - p1) & _M]
        while i <= n - 32:
            for j in range(4):
                v[j] = step(v[j], int.from_bytes(data[i + 8 * j : i + 8 * j + 8], "little"))
            i += 32
        h = (rotl(v[0], 1) + rotl(v[1], 7) + rotl(v[2], 12) + rotl(v[3], 18)) & _M
        for x in v:
            h = ((h ^ step(0, x)) * p1 + p4) & _M
    else:
        h = (seed + p5) & _M
    h = (h + n) & _M
    while i + 8 <= n:
        h = (rotl(h ^ step(0, int.from_bytes(data[i : i + 8], "little")), 27) * p1 + p4) & _M
        i += 8
    if i + 4 <= n:
        h = (rotl(h ^ (int.from_bytes(data[i : i + 4], "little") * p1 & _M), 23) * p2 + p3) & _M
        i += 4
    while i < n:
        h = rotl(h ^ (data[i] * p5 & _M), 11) * p1 & _M
        i += 1
    h = (h ^ (h >> 33)) * p2 & _M
    h = (h ^ (h >> 29)) * p3 & _M
    return h ^ (h >> 32)


def twox128(name: str) -> bytes:
    raw = name.encode()
    return struct.pack("<QQ", xxh64(raw, 0), xxh64(raw, 1))


def ss58(pubkey: bytes, prefix: int = 42) -> str:
    raw = bytes([prefix]) + pubkey
    raw += hashlib.blake2b(b"SS58PRE" + raw, digest_size=64).digest()[:2]
    n, out = int.from_bytes(raw, "big"), ""
    while n:
        n, r = divmod(n, 58)
        out = _B58[r] + out
    return "1" * (len(raw) - len(raw.lstrip(b"\0"))) + out


def compact(b: bytes) -> tuple[int, int]:
    """SCALE compact integer: (value, bytes used)."""
    mode = b[0] & 3
    if mode == 0:
        return b[0] >> 2, 1
    if mode == 1:
        return int.from_bytes(b[:2], "little") >> 2, 2
    if mode == 2:
        return int.from_bytes(b[:4], "little") >> 2, 4
    n = (b[0] >> 2) + 4
    return int.from_bytes(b[1 : 1 + n], "little"), 1 + n


def decode_vec(raw: str | None, dtype: str) -> np.ndarray:
    if not raw:
        return np.zeros(0, dtype)
    b = bytes.fromhex(raw[2:])
    n, used = compact(b)
    size = np.dtype(dtype).itemsize
    if len(b) - used != n * size:
        raise ChainError("unexpected storage layout; the runtime may have changed")
    return np.frombuffer(b, dtype, n, used)


def _key(item: str, *u16: int) -> str:
    raw = twox128("SubtensorModule") + twox128(item) + b"".join(struct.pack("<H", x) for x in u16)
    return "0x" + raw.hex()


@dataclass
class Rpc:
    network: str = "finney"
    timeout: float = 20.0
    retries: int = 2

    def __post_init__(self) -> None:
        if self.network not in ENDPOINTS:
            raise ChainError(f"unknown network {self.network!r}; use {' or '.join(ENDPOINTS)}")

    def call(self, method: str, params: list[Any]) -> Any:
        if method not in READ_METHODS:
            raise ChainError(f"refusing to call {method}: PayTruth is read-only")
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            for url in ENDPOINTS[self.network]:
                req = urllib.request.Request(
                    url, body, {"Content-Type": "application/json", "User-Agent": "paytruth"}
                )
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout) as r:
                        d = json.load(r)
                    if "error" in d:
                        raise ChainError(str(d["error"].get("message", d["error"])))
                    return d["result"]
                except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, ChainError) as e:
                    last = e
            if attempt < self.retries:
                time.sleep(1.5 * (attempt + 1))
        raise ChainError(f"could not read the {self.network} chain: {last}")


@dataclass
class SubnetState:
    netuid: int
    mechanism: int
    block: int
    hotkeys: list[str]
    incentive: np.ndarray
    last_update: np.ndarray
    permit: np.ndarray

    @property
    def pay(self) -> dict[str, float]:
        total = float(self.incentive.sum())
        if not total:
            return {}
        return {h: float(v) / total for h, v in zip(self.hotkeys, self.incentive, strict=True) if v}

    def health(self, stale_after: int = 7200) -> list[dict[str, Any]]:
        """What a chain-only monitor can see: activity and spread of pay, never correctness."""
        pay = np.array(sorted(self.pay.values(), reverse=True))
        age = self.block - self.last_update[self.permit] if self.permit.any() else np.zeros(0)
        fresh = int((age < stale_after).sum())
        top = float(pay[0]) if pay.size else 1.0
        return [
            {"name": "validators setting weights", "ok": fresh > 0,
             "detail": f"{fresh} of {int(self.permit.sum())} permitted set them in the last {stale_after:,} blocks, about {stale_after / 7200:g} day"},
            {"name": "miners earning", "ok": pay.size >= 5, "detail": f"{pay.size} with incentive above zero"},
            {"name": "pay is spread out", "ok": bool(self.pay) and top < 0.5,
             "detail": f"largest share {100 * top:.1f}%" if self.pay else "no miner is paid"},
        ]


def read_subnet(netuid: int, *, network: str = "finney", mechanism: int = 0, rpc: Rpc | None = None) -> SubnetState:
    """Incentive, hotkeys, permits and activity for one subnet, all at one finalized block."""
    if not 0 <= netuid < MECH_STRIDE:
        raise ChainError(f"netuid must be between 0 and {MECH_STRIDE - 1}")
    rpc = rpc or Rpc(network)
    head = rpc.call("chain_getFinalizedHead", [])
    block = int(rpc.call("chain_getHeader", [head])["number"], 16)

    def query(keys: list[str]) -> dict[str, str | None]:
        got = rpc.call("state_queryStorageAt", [keys, head])
        return {k: v for change in got for k, v in change["changes"]}

    ix = netuid + mechanism * MECH_STRIDE
    k_inc, k_upd = _key("Incentive", ix), _key("LastUpdate", ix)
    k_permit, k_n = _key("ValidatorPermit", netuid), _key("SubnetworkN", netuid)
    got = query([k_inc, k_upd, k_permit, k_n])
    if not got.get(k_n):
        raise ChainError(f"subnet {netuid} was not found on {rpc.network}")
    n = int.from_bytes(bytes.fromhex(got[k_n][2:]), "little")
    keys = [_key("Keys", netuid, uid) for uid in range(n)]
    found: dict[str, str | None] = {}
    for i in range(0, n, 128):
        found.update(query(keys[i : i + 128]))
    hot = [ss58(bytes.fromhex(found[k][2:])) if found.get(k) else f"uid-{u}" for u, k in enumerate(keys)]

    def fit(a: np.ndarray) -> np.ndarray:
        return np.concatenate([a, np.zeros(max(0, n - a.size), a.dtype)])[:n]

    return SubnetState(
        netuid, mechanism, block, hot,
        fit(decode_vec(got.get(k_inc), "<u2")),
        fit(decode_vec(got.get(k_upd), "<u8")).astype(np.int64),
        fit(decode_vec(got.get(k_permit), "u1")).astype(bool),
    )
