import numpy as np
import pytest
from conftest import world

from paytruth.checks import Policy, evaluate
from paytruth.drills import false_alarms, run_drills
from paytruth.ledger import LedgerError


def status(led, id, **policy):
    return evaluate(led, Policy(**policy)).check(id).status


def test_a_sound_subnet_passes(good_world):
    r = evaluate(good_world)
    assert r.status == "pass" and r.summary["pay_share"]["proven"] == pytest.approx(1)


def test_paying_people_with_no_edge_fails():
    led = world([0.2] * 5 + [0.0] * 5, pay=[1] * 5 + [9] * 5)
    r = evaluate(led)
    assert r.check("PT001").status == "fail" and r.check("PT004").status == "fail"
    assert r.summary["pay_share"]["proven"] == pytest.approx(0.1, abs=1e-6)


def test_paying_miners_worse_than_free_fails():
    r = evaluate(world([0.2] * 8 + [-0.3] * 2))
    assert r.check("PT002").status == "fail"
    assert {m["miner"] for m in r.miners if m["verdict"] == "worse"} == {"m08", "m09"}


def test_shared_shocks_do_not_make_miners_look_proven():
    """All miners ride the same market swings. Counting rounds as independent would 'prove' them."""
    r = evaluate(world([0.0] * 10, shock=0.5, noise=0.05, seed=3))
    assert r.summary["pay_share"]["proven"] == 0


def test_overlapping_outcomes_do_not_make_miners_look_proven():
    """Nobody has an edge, but outcomes take 24 hours, so neighbouring answers share their luck.

    Half-day blocks would claim an edge in many of these worlds. The automatic length must not.
    """
    from paytruth.stats import blocked_mean

    rng, hours, wrong = np.random.default_rng(0), 28 * 24, {12: 0, 48: 0}
    for _ in range(400):
        x = np.convolve(rng.normal(size=hours + 23), np.ones(24), "valid")
        for h in wrong:
            wrong[h] += blocked_mean(x.reshape(-1, h).sum(1), np.full(hours // h, h))["p"][0] < 0.05
    assert wrong[12] / 400 > 0.15 and wrong[48] / 400 < 0.10
    led = world([0.0] * 5)
    assert Policy().for_ledger(led).block_hours == 24
    led.meta["horizon_hours"] = 24
    assert Policy().for_ledger(led).block_hours == 48 and Policy(block_hours=6).for_ledger(led).block_hours == 6


def test_too_little_data_is_unknown_never_pass():
    r = evaluate(world([0.5] * 6, days=2))
    assert r.check("PT001").status == "unknown" and r.check("PT003").status == "unknown" and r.status == "unknown"


def test_paid_but_silent_miners_count_as_thin(good_world):
    led = good_world.with_pay({"m00": 1, "ghost": 1})
    r = evaluate(led)
    assert r.summary["pay_share"]["thin"] == pytest.approx(0.5)
    assert next(m for m in r.miners if m["miner"] == "ghost")["gain"] is None


def test_copies_and_frozen_answers(good_world):
    led = good_world
    out = led.output.copy()
    a, b = led.miner_ix == 0, led.miner_ix == 1
    out[b] = out[a]
    out[led.miner_ix == 2] = 5
    object.__setattr__(led, "output", out)
    r = evaluate(led)
    assert r.check("PT006").data["miners"] == 2 and r.check("PT007").data["miners"] == 1


def test_streams_stop_different_tasks_counting_as_repeats():
    from paytruth.checks import frozen_share
    from paytruth.ledger import build

    rows = {
        "round": ["a1", "b1", "a2", "b2"], "time": [1e9, 1e9, 2e9, 2e9], "miner": ["x"] * 4,
        "score": [1] * 4, "baseline": [0] * 4, "output_id": [1, 1, 2, 2],
    }
    assert frozen_share(build({**rows, "stream": ["a", "b", "a", "b"]}))[0] == 0
    assert frozen_share(build({**rows, "output_id": [1, 2, 1, 2], "stream": ["a", "b", "a", "b"]}))[0] == 1


def test_without_fingerprints_the_copy_checks_are_left_out():
    r = evaluate(world([0.2] * 6, fingerprints=False))
    assert "PT006" not in {c.id for c in r.checks}


def test_a_miner_that_breaks_is_noticed():
    led = world([0.3] * 10, seed=5)
    s = led.score.copy()
    s[(led.miner_ix == 4) & (led.time > led.round_time.max() - 3 * 86400)] -= 0.6
    object.__setattr__(led, "score", s)
    r = evaluate(led)
    assert r.check("PT008").status == "warn" or r.check("PT008").status == "fail"
    assert [m["miner"] for m in r.miners if m["broke_recently"]] == ["m04"]


def test_blend_check_rewards_diversity_not_solo_skill():
    """Two half-right specialists beat the baseline together."""
    from paytruth.ledger import build

    rng = np.random.default_rng(0)
    cols = {k: [] for k in ("round", "time", "miner", "score", "baseline")}
    for r in range(600):
        odd = rng.random() < 0.5
        for m, p in (("a", 0.8 if odd else 0.1), ("b", 0.1 if odd else 0.8), ("c", 0.25)):
            for k, v in zip(cols, (r, 1.7e9 + r * 1800, m, np.log(p), np.log(0.3)), strict=True):
                cols[k].append(v)
    led = build(cols, meta={"score_kind": "log_prob"}).with_pay({"a": 1, "b": 1})
    r = evaluate(led)
    assert r.check("PT005").status == "pass" and r.check("PT005").data["mean"] > 0.3


    # Neither miner is proven alone, so an accuracy subnet fails and an information subnet is warned.
    assert evaluate(led, Policy(goal="accuracy", proven_pay_fail=1.1)).check("PT001").status == "fail"
    assert evaluate(led, Policy(goal="information", proven_pay_fail=1.1)).check("PT001").status == "warn"


def test_the_information_goal_excuses_nothing_when_the_blend_fails():
    led = world([0.2] * 5 + [0.0] * 5, pay=[1] * 5 + [9] * 5)
    led.meta.update(score_kind="log_prob", goal="information")
    r = evaluate(led)
    assert r.check("PT005").status == "fail" and r.check("PT001").status == "fail"


def test_one_answer_per_task_judges_what_was_served():
    from paytruth.ledger import build

    n = 200
    rng = np.random.default_rng(0)
    led = build({
        "round": range(n), "time": [1.7e9 + i * 7200 for i in range(n)], "miner": [f"m{i % 3}" for i in range(n)],
        "score": rng.normal(1, 0.5, n), "baseline": [0] * n,
    })
    r = evaluate(led)
    assert r.summary["mode"] == "served" and r.status == "pass" and "pay_share" not in r.summary


def test_pay_for_miners_missing_from_the_ledger_is_never_reassuring(good_world):
    with pytest.raises(LedgerError, match="hotkeys"):
        evaluate(good_world.with_pay({"someone-else": 1}))
    assert evaluate(good_world.with_pay({"m00": 1, "someone-else": 9})).status == "unknown"


def test_no_pay_is_an_error(good_world):
    from dataclasses import replace

    with pytest.raises(LedgerError, match="no pay"):
        evaluate(replace(good_world, pay=good_world.pay * 0))


@pytest.mark.parametrize("d", [{"nope": 1}, {"alpha": 2}, {"block_hours": -1}, {"recent_hours": 0}, {"min_blocks": 1}, {"goal": "x"}, {"alpha": "x"}])
def test_policy_rejects_nonsense(d):
    with pytest.raises(LedgerError):
        Policy.from_dict(d)


def test_drills_catch_every_fault_and_do_not_touch_the_ledger():
    led = world([0.3] * 12, noise=0.6, seed=2)
    before = led.score.copy()
    d = run_drills(led, victims=3, days=(1, 5))
    late = {x["fault"]: x["caught"]["any"] for x in d["results"] if x["days"] == 5}
    assert late == {"free-copy": 3, "clone": 3, "stale": 3, "degraded": 3}
    assert np.array_equal(before, led.score)


def test_false_alarms_stay_rare():
    fa = false_alarms(world([0.2] * 20, shock=0.3, seed=9), worlds=200)
    assert fa["worlds_with_any_claim"] <= 0.10


def test_drills_need_someone_to_break():
    with pytest.raises(LedgerError, match="nothing to break"):
        run_drills(world([0.0] * 6))
