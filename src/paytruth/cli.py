"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

from . import __version__, adapters
from .chain import ChainError, read_subnet
from .checks import Policy, evaluate
from .drills import false_alarms, run_drills
from .fetch import FetchError
from .ledger import Ledger, LedgerError, load, load_pay
from .report import drills_text, html, markdown, text

EXIT = {"pass": 0, "warn": 0, "unknown": 3, "fail": 1}
USAGE_ERROR = 2


def _policy(path: str | None) -> Policy:
    p = Path(path) if path else Path("paytruth.toml")
    if not p.exists():
        if path:
            raise LedgerError(f"no such policy file: {p}")
        return Policy()
    try:
        data = tomllib.loads(p.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise LedgerError(f"{p}: {e}") from None
    return Policy.from_dict(data.get("policy", {}))


def _attach_pay(led: Ledger, spec: str) -> Ledger:
    if spec.startswith("chain:"):
        parts = spec.split(":")
        try:
            netuid = int(parts[1])
        except (IndexError, ValueError):
            raise LedgerError("use --pay chain:NETUID, or chain:NETUID:test for testnet") from None
        network = parts[2] if len(parts) > 2 else "finney"
        state = read_subnet(netuid, network=network)
        if not state.pay:
            raise LedgerError(f"subnet {netuid} on {network} pays no miner right now")
        led = led.with_pay(state.pay)
        led.meta["pay_source"] = f"on-chain incentive, {network} block {state.block}"
        return led
    return led.with_pay(load_pay(spec))


def _source(a: argparse.Namespace) -> Ledger:
    """A ledger file, or an adapter name with key=value options."""
    if a.source in adapters.names() and not Path(a.source).exists():
        adapter = adapters.get(a.source)
        opts = {}
        for item in a.options:
            k, eq, v = item.partition("=")
            if not eq or k not in adapter.options:
                raise LedgerError(f"{a.source} does not take {item!r}; options: {', '.join(adapter.options)}")
            opts[k] = v
        print(f"Loading {adapter.summary} ...", file=sys.stderr)
        led = adapter.load(**opts)
    else:
        if a.options:
            raise LedgerError("key=value options only apply to adapters, not files")
        led = load(a.source, higher_is_better=not a.lower_is_better)
        if a.horizon is not None:
            if not 0 <= a.horizon <= 24 * 60:
                raise LedgerError("--horizon is in hours, between 0 and 1440")
            led.meta["horizon_hours"] = a.horizon
        if a.log_prob:
            led.meta["score_kind"] = "log_prob"
    led = _attach_pay(led, a.pay) if a.pay else led
    return led.anonymous() if a.anonymous else led


def _write(path: str, body: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body, encoding="utf-8")


def cmd_check(a: argparse.Namespace) -> int:
    led = _source(a)
    if a.save:
        led.save(a.save)
    chain = None
    if a.chain is not None:
        state = read_subnet(a.chain, network=a.network)
        chain = {"netuid": a.chain, "block": state.block, "checks": state.health()}
    report = evaluate(led, _policy(a.policy))
    if chain:
        report.meta["chain_view"] = chain
    if a.html:
        _write(a.html, html(report))
    if a.json:
        _write(a.json, json.dumps(report.to_dict(), indent=2))
    if a.markdown:
        _write(a.markdown, markdown(report))
    print(text(report, top=a.top))
    code = EXIT[report.status]
    return 1 if a.strict and report.status in ("warn", "unknown") else code


def cmd_drill(a: argparse.Namespace) -> int:
    led = _source(a)
    pol = _policy(a.policy)
    out: dict[str, Any] = run_drills(led, pol, victims=a.victims)
    out["false_alarms"] = false_alarms(led, pol)
    if a.json:
        _write(a.json, json.dumps(out, indent=2))
    print(drills_text(out))
    return 0


def cmd_chain(a: argparse.Namespace) -> int:
    s = read_subnet(a.netuid, network=a.network)
    if a.pay_out:
        _write(a.pay_out, json.dumps(s.pay, indent=2))
    print(f"Subnet {a.netuid} on {a.network}, block {s.block}: what a chain-only monitor sees\n")
    for c in s.health():
        print(f"  {'ok  ' if c['ok'] else 'LOOK'}  {c['name']}: {c['detail']}")
    print("\nNone of this says whether a single answer was right. That needs outcomes: paytruth check.")
    return 0


def cmd_adapters(a: argparse.Namespace) -> int:
    for n in adapters.names():
        ad = adapters.get(n)
        print(f"{n:8} {ad.summary}")
        for k, v in ad.options.items():
            print(f"         {k}=  {v}")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="paytruth",
        description="Is your Bittensor subnet paying for answers that turned out to be right?",
        epilog="exit codes: 0 pass or warn, 1 fail, 2 bad input, 3 not enough data",
    )
    p.add_argument("--version", action="version", version=f"paytruth {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def source(q: argparse.ArgumentParser) -> None:
        q.add_argument("source", help="ledger file (.jsonl, .csv, .npz) or adapter name")
        q.add_argument("options", nargs="*", help="adapter options as key=value")
        q.add_argument("--pay", help="pay file (.json or .csv), or chain:NETUID to read it from the chain")
        q.add_argument("--policy", help="policy file (default: paytruth.toml if present)")
        q.add_argument("--lower-is-better", action="store_true", help="scores are errors")
        q.add_argument("--horizon", type=float, metavar="HOURS", help="how long after an answer its outcome is known")
        q.add_argument("--log-prob", action="store_true", help="scores are log probabilities: adds the blend test, PT005")
        q.add_argument("--anonymous", action="store_true", help="hide miner ids, for results you will share")
        q.add_argument("--json", metavar="FILE", help="write the full result as JSON")

    c = sub.add_parser("check", help="compare pay with outcomes and print a verdict")
    source(c)
    c.add_argument("--html", metavar="FILE", help="write a self-contained HTML report")
    c.add_argument("--markdown", metavar="FILE", help="write a Markdown summary, e.g. for a CI job page")
    c.add_argument("--save", metavar="FILE.npz", help="save the ledger so the check can be repeated offline")
    c.add_argument("--chain", type=int, metavar="NETUID", help="also show what a chain-only monitor sees")
    c.add_argument("--network", default="finney", choices=["finney", "test"])
    c.add_argument("--top", type=int, default=10, help="miners to list (default 10)")
    c.add_argument("--strict", action="store_true", help="exit 1 on warnings and missing evidence too")
    c.set_defaults(fn=cmd_check)

    d = sub.add_parser("drill", help="break paid miners on purpose and see what the checks catch")
    source(d)
    d.add_argument("--victims", type=int, default=6, help="how many paid miners to break (default 6)")
    d.set_defaults(fn=cmd_drill)

    h = sub.add_parser("chain", help="read a subnet's public state: the view without outcomes")
    h.add_argument("netuid", type=int)
    h.add_argument("--network", default="finney", choices=["finney", "test"])
    h.add_argument("--pay-out", metavar="FILE", help="save current pay as JSON")
    h.set_defaults(fn=cmd_chain)

    sub.add_parser("adapters", help="list subnets with a ready-made adapter").set_defaults(fn=cmd_adapters)
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    a = parser().parse_args(argv)
    try:
        return a.fn(a)
    except (LedgerError, ChainError, FetchError) as e:
        print(f"paytruth: {e}", file=sys.stderr)
        return USAGE_ERROR
    except ImportError as e:
        if "pyarrow" in str(e):
            print('paytruth: this adapter needs pyarrow: python -m pip install pyarrow', file=sys.stderr)
            return USAGE_ERROR
        raise


if __name__ == "__main__":
    raise SystemExit(main())
