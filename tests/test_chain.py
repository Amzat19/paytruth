import struct

import numpy as np
import pytest

from paytruth import chain
from paytruth.chain import ChainError, Rpc, compact, decode_vec, read_subnet, ss58, twox128, xxh64


def test_hashes_match_published_vectors():
    assert xxh64(b"") == 0xEF46DB3751D8E999
    assert xxh64(b"abc") == 0x44BC2CF5AD770999
    assert twox128("System").hex() == "26aa394eea5630e07c48ae0c9558cef7"
    assert twox128("Account").hex() == "b99d880ec681799c0cf30e8886371da9"


def test_ss58_of_alice():
    pub = bytes.fromhex("d43593c715fdd31c61141abd04a99fd6822c8558854ccde39a5684e7a56da27d")
    assert ss58(pub) == "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"


@pytest.mark.parametrize("n", [0, 63, 64, 16383, 16384, 2**30 - 1])
def test_compact(n):
    raw = bytes([n << 2]) if n < 64 else struct.pack("<H", n << 2 | 1) if n < 2**14 else struct.pack("<I", n << 2 | 2)
    assert compact(raw) == (n, len(raw))


def test_changed_layout_is_an_error_not_garbage():
    with pytest.raises(ChainError, match="layout"):
        decode_vec("0x0c0100", "<u2")


def test_only_read_methods_can_be_called():
    for method in ("author_submitExtrinsic", "author_insertKey", "state_call"):
        with pytest.raises(ChainError, match="read-only"):
            Rpc().call(method, [])


class FakeRpc:
    network = "finney"

    def call(self, method, params):
        if method == "chain_getFinalizedHead":
            return "0xhead"
        if method == "chain_getHeader":
            return {"number": hex(10_000)}
        store = {
            chain._key("SubnetworkN", 7): "0x0300",
            chain._key("Incentive", 7): "0x0c" + np.array([0, 300, 100], "<u2").tobytes().hex(),
            chain._key("LastUpdate", 7): "0x0c" + np.array([9_990, 1, 1], "<u8").tobytes().hex(),
            chain._key("ValidatorPermit", 7): "0x0c010000",
            **{chain._key("Keys", 7, i): "0x" + bytes([i + 1] * 32).hex() for i in range(3)},
        }
        return [{"changes": [[k, store.get(k)] for k in params[0]]}]


def test_read_subnet_and_chain_view():
    s = read_subnet(7, rpc=FakeRpc())
    assert list(s.pay.values()) == [0.75, 0.25] and s.block == 10_000
    view = {c["name"]: c["ok"] for c in s.health()}
    assert view == {"validators setting weights": True, "miners earning": False, "pay is spread out": False}
    with pytest.raises(ChainError, match="not found"):
        read_subnet(8, rpc=FakeRpc())
    with pytest.raises(ChainError):
        read_subnet(-1, rpc=FakeRpc())


@pytest.mark.live
def test_live_subnet():
    s = read_subnet(50)
    assert len(s.hotkeys) > 100 and abs(sum(s.pay.values()) - 1) < 1e-9
