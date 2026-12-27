import numpy as np
import pytest

from paytruth import adapters
from paytruth.adapters import sn18, sn50
from paytruth.ledger import LedgerError


def test_bins_cover_everything():
    p = sn50.bell_curve()
    assert p.size == 32 and p.sum() == pytest.approx(1) and (p > 0).all() and p.argmax() in (15, 16)


def test_outcome_bin_edges():
    one = np.ones(5)
    move = np.exp(np.array([0.0, 0.41, -0.41, 50, -50]))
    assert sn50.outcome_bin(one, move, one, 60).tolist() == [16, 17, 14, 31, 0]
    assert sn50.outcome_bin(one[:1], np.array([np.nan]), one[:1], 60).tolist() == [-1]


def test_baseline_never_uses_the_future():
    rng = np.random.default_rng(0)
    t = np.arange(200) * 900
    k = rng.integers(0, 32, 200)
    full = sn50.climatology(t, k, 60)
    changed = k.copy()
    changed[100:] = 3
    again = sn50.climatology(t, changed, 60)
    assert np.array_equal(full[:100], again[:100])
    # Round 100 starts at 90,000 s. A one-hour outcome from round 96 lands at that very second,
    # which is too late: outcomes must be known a minute before.
    late = k.copy()
    late[96] = (k[96] + 1) % 32
    assert np.array_equal(sn50.climatology(t, late, 60)[97:101], full[97:101])
    early = k.copy()
    early[95] = k[100]
    if k[95] != k[100]:
        assert sn50.climatology(t, early, 60)[100] > full[100]


def test_log_prob_rewards_the_bin_that_happened():
    c = np.zeros((1, 1, 32), np.uint16)
    c[0, 0, 5] = 1000
    n = np.array([1000])
    assert sn50.log_prob(c, n, np.array([[5]]))[0, 0] > -0.02
    assert sn50.log_prob(c, n, np.array([[6]]))[0, 0] < -7
    assert np.isnan(sn50.log_prob(c, n, np.array([[-1]]))[0, 0])


def test_zeus_byte_offsets():
    size = 28171 + 4 * 361 * 721 * 1440
    assert sn18.value_offset(size, 0, -90, -180) == 28171
    assert sn18.value_offset(size, 0, -90, -179.75) == 28175
    assert sn18.value_offset(size, 0, -89.75, -180) == 28171 + 4 * 1440
    assert sn18.value_offset(size, 360, 90, 179.75) == size - 4


@pytest.mark.parametrize("opts", [{"pot": "x"}, {"days": 0}, {"days": 90, "end": "2026-12-01"}, {"end": "yesterday"}])
def test_sn50_bad_options(opts):
    with pytest.raises(LedgerError):
        adapters.get("sn50").load(**opts)


def test_registry():
    assert {"sn50", "sn18"} <= set(adapters.names())
    with pytest.raises(LedgerError, match="no adapter"):
        adapters.get("sn999")


@pytest.mark.live
def test_sn50_live_two_days():
    pytest.importorskip("pyarrow")
    led = adapters.get("sn50").load(days=2)
    assert len(led) > 50_000 and led.has_pay
