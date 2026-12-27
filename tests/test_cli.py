import json
from pathlib import Path

import pytest
from conftest import world

from paytruth.cli import main

ROOT = Path(__file__).parents[1]


@pytest.fixture
def files(tmp_path):
    world([0.2] * 8, seed=1).save(tmp_path / "good.npz")
    world([0.2] * 4 + [0.0] * 4, pay=[1] * 4 + [9] * 4).save(tmp_path / "bad.npz")
    world([0.2] * 6, days=3).save(tmp_path / "short.npz")
    return tmp_path


@pytest.mark.parametrize(("name", "code"), [("good", 0), ("bad", 1), ("short", 3), ("absent", 2)])
def test_exit_codes(files, name, code, capsys):
    assert main(["check", str(files / f"{name}.npz")]) == code
    capsys.readouterr()


def test_strict_turns_missing_evidence_into_failure(files, capsys):
    assert main(["check", str(files / "short.npz"), "--strict"]) == 1
    capsys.readouterr()


def test_outputs(files, capsys):
    args = ["check", str(files / "bad.npz"), "--html", str(files / "o/r.html"), "--json", str(files / "r.json"), "--markdown", str(files / "r.md")]
    assert main(args) == 1
    assert "Pay is not backed by outcomes" in capsys.readouterr().out
    page = (files / "o/r.html").read_text(encoding="utf-8")
    assert "http" not in page.replace("http-equiv", "")  # self-contained: nothing is fetched
    data = json.loads((files / "r.json").read_text())
    assert data["status"] == "fail" and data["schema"] == "paytruth-report/1"
    assert "| FAIL | PT001" in (files / "r.md").read_text(encoding="utf-8")


def test_hostile_miner_names_cannot_inject_html(tmp_path, capsys):
    evil = "<script>alert(1)</script>"
    led = world([0.2] * 6)
    names = led.miners.astype("U40")
    names[0] = evil
    object.__setattr__(led, "miners", names)
    led.save(tmp_path / "e.npz")
    main(["check", str(tmp_path / "e.npz"), "--html", str(tmp_path / "e.html")])
    capsys.readouterr()
    assert evil not in (tmp_path / "e.html").read_text(encoding="utf-8")


def test_policy_file_changes_the_verdict(files, capsys):
    (files / "p.toml").write_text("[policy]\nproven_pay_fail = 0.05\nproven_pay_warn = 0.06\n")
    main(["check", str(files / "bad.npz"), "--policy", str(files / "p.toml"), "--json", str(files / "r.json")])
    capsys.readouterr()
    assert json.loads((files / "r.json").read_text())["checks"][0]["status"] == "pass"
    (files / "p.toml").write_text("[policy]\ntypo = 1\n")
    assert main(["check", str(files / "bad.npz"), "--policy", str(files / "p.toml")]) == 2
    assert "typo" in capsys.readouterr().err


def test_bad_arguments_explain_themselves(files, capsys):
    assert main(["check", "sn50", "colour=red"]) == 2
    assert "options: pot, days, end" in capsys.readouterr().err
    assert main(["check", str(files / "good.npz"), "--pay", "chain:x"]) == 2
    assert "chain:NETUID" in capsys.readouterr().err


def test_drill_command(files, capsys):
    assert main(["drill", str(files / "good.npz"), "--victims", "2", "--json", str(files / "d.json")]) == 0
    assert "False alarms" in capsys.readouterr().out
    assert json.loads((files / "d.json").read_text())["results"]


def test_bundled_snapshots_give_the_documented_results(capsys, tmp_path):
    assert main(["check", str(ROOT / "examples/sn50-24h-crypto.npz"), "--json", str(tmp_path / "a.json")]) == 0
    a = json.loads((tmp_path / "a.json").read_text())
    assert a["summary"]["pay_share"]["proven"] == pytest.approx(0.242, abs=0.005)
    assert {c["id"]: c["status"] for c in a["checks"]}["PT005"] == "warn"
    assert a["status"] == "warn"
    assert all(m["miner"].startswith("miner-") for m in a["miners"])
    assert main(["check", str(ROOT / "examples/sn18-temperature.npz")]) == 0
    capsys.readouterr()


def test_the_validator_example_end_to_end(tmp_path, capsys):
    import runpy

    runpy.run_path(str(ROOT / "examples/validator_ledger.py"))["main"](str(tmp_path))
    args = ["check", str(tmp_path / "ledger.jsonl"), "--pay", str(tmp_path / "pay.json"), "--horizon", "1", "--json", str(tmp_path / "r.json")]
    assert main([*args, "--policy", str(ROOT / "examples/paytruth.toml")]) == 1
    verdict = {m["miner"]: m["verdict"] for m in json.loads((tmp_path / "r.json").read_text())["miners"]}
    assert verdict == {
        "careful": "proven", "decent": "proven", "average": "unproven", "lucky-looking": "unproven", "sloppy": "worse",
    }
    capsys.readouterr()


def test_an_undeclared_outcome_window_is_pointed_out(files, capsys):
    main(["check", str(files / "good.npz")])
    assert "--horizon" in capsys.readouterr().out
    main(["check", str(files / "good.npz"), "--horizon", "2"])
    assert "does not say how long" not in capsys.readouterr().out
    assert main(["check", str(files / "good.npz"), "--horizon", "-1"]) == 2
