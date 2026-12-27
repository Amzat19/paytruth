import json

import numpy as np
import pytest

from paytruth.ledger import LedgerError, Recorder, build, load, load_pay

ROW = {"round": ["a", "a"], "time": [1e9, 1e9], "miner": ["x", "y"], "score": [1, 2], "baseline": [0, 0]}


def bad(**kw):
    return {**ROW, **kw}


@pytest.mark.parametrize(("rows", "message"), [
    ({"round": ["a"]}, "missing column"),
    (bad(miner=["x", "x"]), "more than one row"),
    (bad(time=[1e9, 2e9]), "more than one time"),
    (bad(time=[1e12, 1e12]), "milliseconds"),
    (bad(time=[1e9, float("nan")]), "time has missing"),
    (bad(score=["one", 2]), "must be numbers"),
    (bad(score=[1]), "different lengths"),
    (bad(score=[float("nan")] * 2), "no row has both"),
    ({k: [] for k in ROW}, "no rows"),
])
def test_bad_exports_get_a_clear_message(rows, message):
    with pytest.raises(LedgerError, match=message):
        build(rows)


def test_errors_are_flipped_so_higher_is_better():
    led = build(bad(score=[1, 3], baseline=[2, 2]), higher_is_better=False)
    assert led.gain.tolist() == [1, -1]


def test_missing_scores_are_dropped_and_counted():
    led = build(bad(score=[1, float("nan")]))
    assert len(led) == 1 and led.meta["dropped_rows"] == 1


def test_pay_is_normalised_and_silent_miners_are_kept():
    led = build(ROW).with_pay({"x": 1, "ghost": 3})
    assert dict(zip(led.miners.tolist(), led.pay.tolist(), strict=True)) == {"x": 0.25, "y": 0.0, "ghost": 0.75}


@pytest.mark.parametrize("pay", [{}, {"x": 0}, {"x": -1}, {"x": float("nan")}])
def test_unusable_pay_is_rejected(pay):
    with pytest.raises(LedgerError):
        build(ROW).with_pay(pay)


def test_recorder_csv_and_snapshot_round_trip(tmp_path):
    rec = Recorder(tmp_path / "deep" / "l.jsonl")
    for m in "xy":
        rec.log(round=1, time=1e9, miner=m, score=0.5, baseline=0.25, output=b"same", stream="BTC")
    led = load(rec.path).with_pay({"x": 2, "y": 1})
    assert led.output[0] == led.output[1] > 0
    led.save(tmp_path / "s.npz")
    back = load(tmp_path / "s.npz")
    assert np.allclose(back.gain, led.gain) and back.miners.tolist() == ["x", "y"] and np.allclose(back.pay, led.pay)
    (tmp_path / "l.csv").write_text("round,time,miner,score,baseline\n1,1000,x,0.5,0.2\n1,1000,y,,0.2\n")
    assert len(load(tmp_path / "l.csv")) == 1


def test_file_errors_name_the_line(tmp_path):
    p = tmp_path / "l.jsonl"
    p.write_text('{"round":1}\n')
    with pytest.raises(LedgerError, match="row 1 has no 'time'"):
        load(p)
    p.write_text("{}\nnot json\n")
    with pytest.raises(LedgerError, match="line 2"):
        load(p)
    (tmp_path / "x.npz").write_bytes(b"junk")
    with pytest.raises(LedgerError):
        load(tmp_path / "x.npz")
    with pytest.raises(LedgerError, match="no such file"):
        load(tmp_path / "none.csv")


def test_pay_files(tmp_path):
    (tmp_path / "p.json").write_text(json.dumps({"x": 1}))
    (tmp_path / "p.csv").write_text("miner,share\nx,0.5\n")
    (tmp_path / "bad.json").write_text("[1]")
    assert load_pay(tmp_path / "p.json") == {"x": 1.0} and load_pay(tmp_path / "p.csv") == {"x": 0.5}
    with pytest.raises(LedgerError):
        load_pay(tmp_path / "bad.json")


def test_anonymous_keeps_the_numbers_and_drops_the_names():
    led = build(ROW).with_pay({"x": 1, "y": 3}).anonymous()
    assert dict(zip(led.miners.tolist(), led.pay.tolist(), strict=True)) == {"miner-001": 0.75, "miner-002": 0.25}
