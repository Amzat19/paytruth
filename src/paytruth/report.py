"""Turn a report into terminal text, Markdown, or one self-contained HTML page."""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from typing import Any

from .checks import PROVEN, THIN, UNPROVEN, WORSE, Report

MARK = {"pass": "PASS", "warn": "WARN", "fail": "FAIL", "unknown": "NO DATA"}
ICON = {"pass": "✓", "warn": "!", "fail": "✕", "unknown": "?"}
NAMES = {
    PROVEN: "Proven better than free", UNPROVEN: "Can't tell apart from free",
    WORSE: "Proven worse than free", THIN: "Too little data",
}
HEADLINE = {
    "pass": "Pay follows answers that turned out right",
    "warn": "Nothing proven wrong, but there are open questions",
    "fail": "Pay is not backed by outcomes",
    "unknown": "Not enough evidence for a verdict",
}


NO_HORIZON = (
    "This ledger does not say how long after an answer its outcome is known. If that is more than 12 hours, "
    "set it with --horizon, or the intervals here are too narrow."
)


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _date(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


def short(miner: str) -> str:
    return miner if len(miner) <= 14 else f"{miner[:6]}…{miner[-4:]}"


def headline(r: Report) -> str:
    if r.summary["mode"] == "served":
        return {
            "pass": "What was served beats the free alternative", "fail": "What was served is worse than free",
            "warn": "What was served is no better than free, as far as we can tell",
        }.get(r.status, HEADLINE["unknown"])
    return HEADLINE[r.status]


def _facts(r: Report) -> str:
    s = r.summary
    return (
        f"{s['answers']:,} answers from {s['miners']} miners over {s['rounds']:,} tasks, "
        f"{_date(s['start'])} to {_date(s['end'])}"
    )


def text(r: Report, top: int = 10) -> str:
    share = r.summary.get("pay_share")
    out = [f"{r.meta.get('source', 'ledger')}: {headline(r)}", _facts(r), ""]
    if "chain_view" in r.meta:
        c = r.meta["chain_view"]
        out.append(f"What a chain-only monitor sees (subnet {c['netuid']}, block {c['block']})")
        out += [f"  {'ok  ' if x['ok'] else 'LOOK'}  {x['name']}: {x['detail']}" for x in c["checks"]]
        out.append("")
    if share:
        out.append("Where the pay went")
        out += [f"  {name:28}{'█' * round(40 * share[k])} {_pct(share[k])}" for k, name in NAMES.items()]
        out.append("")
    out.append("Checks")
    out += [f"  {MARK[c.status]:8}{c.id}  {c.title}\n          {c.detail}" for c in r.checks]
    if top and r.miners:
        out += ["", f"Top {min(top, len(r.miners))} by pay", f"  {'miner':16}{'pay':>7}  {'vs free baseline (95% interval)':36}verdict"]
        for m in r.miners[:top]:
            gain = "no answers" if m["gain"] is None else f"{m['gain']:+.4f}"
            if m["low"] is not None:
                gain += f"  ({m['low']:+.4f} to {m['high']:+.4f})"
            out.append(f"  {short(m['miner']):16}{_pct(m['pay']):>7}  {gain:36}{NAMES[m['verdict']]}")
    if not r.summary["horizon_declared"]:
        out += ["", f"Note: {NO_HORIZON}"]
    if r.meta.get("caution"):
        out += ["", f"Read this first: {r.meta['caution']}"]
    out += ["", f"Result: {MARK[r.status]}"]
    return "\n".join(out)


def _cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def markdown(r: Report) -> str:
    share = r.summary.get("pay_share")
    out = [f"## PayTruth: {headline(r)}", "", f"{_cell(str(r.meta.get('source', 'ledger')))}. {_facts(r)}.", ""]
    if share:
        out += ["| Where the pay went | Share |", "|---|---:|"]
        out += [f"| {n} | {_pct(share[k])} |" for k, n in NAMES.items()] + [""]
    out += ["| Result | Check | Evidence |", "|---|---|---|"]
    out += [f"| {MARK[c.status]} | {c.id} {c.title} | {_cell(c.detail)} |" for c in r.checks]
    if not r.summary["horizon_declared"]:
        out += ["", f"Note: {NO_HORIZON}"]
    if r.meta.get("caution"):
        out += ["", f"> {_cell(r.meta['caution'])}"]
    return "\n".join(out) + "\n"


def drills_text(d: dict[str, Any]) -> str:
    days = sorted({x["days"] for x in d["results"]})
    n = len(d["victims"])
    out = [
        f"Broke {n} paid, proven miners on purpose. Caught, by days since the fault began:", "",
        f"  {'fault':12}" + "".join(f"{f'{x:g}d':>7}" for x in days) + "   what it does",
    ]
    for f in dict.fromkeys(x["fault"] for x in d["results"]):
        row = [x for x in d["results"] if x["fault"] == f]
        out.append(f"  {f:12}" + "".join(f"{x['caught']['any']}/{n}".rjust(7) for x in row) + f"   {row[0]['what']}")
    a = d["false_alarms"]
    out += [
        "", f"Chain view: {d['chain_view']}.",
        f"False alarms: in {a['worlds']} simulated worlds where nobody had an edge, "
        f"{_pct(a['worlds_with_any_claim'])} produced any claim that someone did.",
    ]
    return "\n".join(out)


CSS = """
:root{color-scheme:light;--page:#f6f7f8;--card:#fff;--ink:#191919;--soft:#666;--line:#e3e5e8;
--proven:#257de0;--unproven:#9aa1a9;--thin:#d3d7db;--worse:#f47230;--good:#0aac23;--warn:#fbb315;--bad:#dc3c3d}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#111;--card:#191919;--ink:#efefef;--soft:#9c9c9c;
--line:#333;--proven:#338ced;--unproven:#858c94;--thin:#4a4f55;--worse:#e76624}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);
font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:940px;margin:0 auto;padding:40px 20px 64px}h1{font-size:32px;line-height:1.2;margin:4px 0 8px;text-wrap:balance}
h2{font-size:19px;margin:0 0 4px}p{margin:0 0 12px;max-width:70ch}.soft{color:var(--soft)}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:22px;margin-top:18px}
.tag{display:inline-flex;align-items:center;gap:7px;font-weight:600;font-size:14px;white-space:nowrap}
.dot{display:inline-grid;place-items:center;width:20px;height:20px;border-radius:50%;font-size:12px;font-weight:700;color:#191919}
.pass{background:var(--good)}.warn{background:var(--warn)}.fail{background:var(--bad);color:#fff}.unknown{background:var(--thin)}
.bar{display:flex;gap:2px;height:28px;margin:14px 0 12px}.bar i{border-radius:4px;min-width:3px}
.key{display:flex;flex-wrap:wrap;gap:6px 22px;font-size:14px}.key b{font-variant-numeric:tabular-nums}
.sw{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:7px}
.proven{background:var(--proven)}.unproven{background:var(--unproven)}.thin{background:var(--thin)}.worse{background:var(--worse)}
.check{display:grid;grid-template-columns:92px 1fr;gap:4px 14px;padding:14px 0;border-top:1px solid var(--line)}
.check:first-of-type{border-top:0}.check h3{font-size:16px;margin:0}.check p{margin:2px 0 0;font-size:15px}
.scroll{overflow-x:auto}.swipe{display:none}svg{display:block;width:100%;min-width:640px;height:auto}svg text{fill:var(--ink);font-size:13px}
svg .t{fill:var(--soft);font-size:12px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 12px 7px 0;border-bottom:1px solid var(--line);white-space:nowrap}
td.n,th.n{text-align:right}summary{cursor:pointer;font-weight:600}
#tip{position:fixed;display:none;pointer-events:none;background:var(--ink);color:var(--card);padding:8px 10px;border-radius:6px;font-size:13px;max-width:300px;z-index:2}
code{font:13px ui-monospace,Consolas,monospace}@media(max-width:700px){.swipe{display:inline}}@media(max-width:560px){.check{grid-template-columns:1fr}h1{font-size:26px}}
"""

JS = """
const tip=document.getElementById('tip');document.querySelectorAll('[data-tip]').forEach(e=>{
const show=ev=>{tip.textContent=e.dataset.tip;tip.style.display='block';const r=e.getBoundingClientRect();
const x=ev.clientX||r.left+r.width/2,y=ev.clientY||r.top;
tip.style.left=Math.max(8,Math.min(x+14,innerWidth-tip.offsetWidth-8))+'px';tip.style.top=Math.max(8,y-tip.offsetHeight-10)+'px'};
e.addEventListener('mousemove',show);e.addEventListener('focus',show);
for(const n of ['mouseleave','blur'])e.addEventListener(n,()=>tip.style.display='none')});
"""


def _ticks(lo: float, hi: float) -> list[float]:
    span = hi - lo
    step = next(s for s in (m * 10**e for e in range(-6, 7) for m in (1, 2, 5)) if span / s <= 7)
    k = int(lo // step)
    return [round(i * step, 10) for i in range(k, k + 12) if lo <= i * step <= hi]


def _tick(t: float) -> str:
    return f"{t:+g}" if t else "0"


def _forest(r: Report, top: int = 15) -> str:
    rows = [m for m in r.miners if m["pay"] > 0 and m["low"] is not None][:top]
    if not rows:
        return "<p>No paid miner has enough answers to draw.</p>"
    left, right, gap, width = 190, 900, 30, 920
    # One very noisy miner must not squash everybody else: cut the axis and mark the cut.
    ends = sorted(max(abs(m["low"]), abs(m["high"])) for m in rows)
    limit = min(ends[-1], 1.6 * ends[len(ends) // 2])
    lo = max(min(0.0, *(m["low"] for m in rows)), -limit) * 1.05
    hi = min(max(0.0, *(m["high"] for m in rows)), limit) * 1.05
    if hi - lo <= 0:
        lo, hi = -1.0, 1.0

    def x(v: float) -> float:
        return left + (min(max(v, lo), hi) - lo) / (hi - lo) * (right - left)

    h = 44 + gap * len(rows)
    out = [f'<svg viewBox="0 0 {width} {h + 22}" role="img" aria-label="Score against the free baseline for the top paid miners">']
    for t in _ticks(lo, hi):
        out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="26" y2="{h - 8}" stroke="var(--line)"/>'
                   f'<text class="t" x="{x(t):.1f}" y="{h + 10}" text-anchor="middle">{_tick(t)}</text>')
    out.append(f'<text class="t" x="0" y="14">Miner, share of pay</text><text class="t" x="{x(0):.1f}" y="14" text-anchor="middle">Free baseline (0)</text>')
    for i, m in enumerate(rows):
        y = 44 + gap * i
        tip = (f"{m['miner']}: {_pct(m['pay'])} of pay. Score vs free baseline {m['gain']:+.4f}, "
               f"95% interval {m['low']:+.4f} to {m['high']:+.4f}. {NAMES[m['verdict']]}. Answered {_pct(m['answered'])} of tasks.")
        color = f"var(--{m['verdict']})"
        cut = "".join(
            f'<text class="t" x="{x(v) + d:.1f}" y="{y - 5}" text-anchor="{a}">{s}</text>'
            for v, d, a, s, off in (
                (lo, 12, "start", f"‹ off the scale, at {m['gain']:+.2f}", m["gain"] < lo),
                (hi, -12, "end", f"off the scale, at {m['gain']:+.2f} ›", m["gain"] > hi),
            ) if off
        )
        out.append(
            f'<g tabindex="0" data-tip="{escape(tip, True)}"><rect x="0" y="{y - gap / 2}" width="{width}" height="{gap}" fill="transparent"/>'
            f'<text x="0" y="{y + 4}">{escape(short(m["miner"]))}</text><text class="t" x="{left - 16}" y="{y + 4}" text-anchor="end">{_pct(m["pay"])}</text>'
            f'<line x1="{x(m["low"]):.1f}" x2="{x(m["high"]):.1f}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="2" stroke-linecap="round"/>'
            f'<circle cx="{x(m["gain"]):.1f}" cy="{y}" r="5" fill="{color}" stroke="var(--card)" stroke-width="2"/>{cut}</g>'
        )
    out.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="22" y2="{h - 8}" stroke="var(--soft)" stroke-width="1.5" stroke-dasharray="6 4"/></svg>')
    return "".join(out)


def _tag(status: str) -> str:
    return f'<span class="tag"><span class="dot {status}">{ICON[status]}</span>{MARK[status].capitalize()}</span>'


def html(r: Report) -> str:
    share, src = r.summary.get("pay_share"), escape(str(r.meta.get("source", "ledger")))
    body = [f'<p class="soft">PayTruth report: {src}</p><h1>{headline(r)}</h1><p class="soft">{_facts(r)}.</p>']
    if r.meta.get("caution"):
        body.append(f"<p><strong>Read this first.</strong> {escape(r.meta['caution'])}</p>")
    if "chain_view" in r.meta:
        c = r.meta["chain_view"]
        items = "".join(
            f'<div class="check"><div>{_tag("pass" if x["ok"] else "warn")}</div><div><h3>{escape(x["name"].capitalize())}</h3>'
            f'<p class="soft">{escape(x["detail"])}</p></div></div>' for x in c["checks"])
        body.append(f'<section><h2>What a chain-only monitor sees</h2><p class="soft">Subnet {c["netuid"]} at block {c["block"]}. '
                    f"None of this says whether an answer was right.</p>{items}</section>")
    if share:
        segs = "".join(
            f'<i class="{k}" style="flex:{share[k]:.5f}" tabindex="0" data-tip="{NAMES[k]}: {_pct(share[k])} of pay"></i>'
            for k in NAMES if share[k] > 0)
        keys = "".join(f'<span><span class="sw {k}"></span>{n} <b>{_pct(share[k])}</b></span>' for k, n in NAMES.items())
        body.append('<section><h2>Where the pay went</h2><p class="soft">Each miner is compared with a free, public method on the '
                    f'same tasks.</p><div class="bar">{segs}</div><div class="key">{keys}</div></section>')
        body.append('<section><h2>Top paid miners against the free baseline</h2><p class="soft">Right of the dashed line is better than free. '
                    f'The bar is the 95% range; if it crosses the line, luck could explain the result. '
                    'A grey line that misses it was not strong enough once we allow for testing many miners.'
                    '<span class="swipe"> Swipe the chart sideways to see all of it.</span></p>'
                    f'<div class="scroll">{_forest(r)}</div></section>')
    checks = "".join(
        f'<div class="check"><div>{_tag(c.status)}</div><div><h3>{escape(c.title)} <code class="soft">{c.id}</code></h3>'
        f'<p class="soft">{escape(c.detail)}</p></div></div>' for c in r.checks)
    body.append(f"<section><h2>Checks</h2>{checks}</section>")

    def num(v: float | None) -> str:
        return "" if v is None else f"{v:+.4f}"

    if r.miners:
        rows = "".join(
            f'<tr><td><code>{escape(m["miner"])}</code></td><td class="n">{_pct(m["pay"])}</td><td class="n">{num(m["gain"])}</td>'
            f'<td class="n">{num(m["low"])}</td><td class="n">{num(m["high"])}</td><td class="n">{_pct(m["answered"])}</td><td>{NAMES[m["verdict"]]}</td></tr>'
            for m in r.miners)
        body.append(f'<section><details><summary>All {len(r.miners)} miners as a table</summary><div class="scroll"><table><thead><tr><th>Miner</th>'
                    '<th class="n">Pay</th><th class="n">Vs free</th><th class="n">Low</th><th class="n">High</th><th class="n">Answered</th><th>Verdict</th>'
                    f"</tr></thead><tbody>{rows}</tbody></table></div></details></section>")
    if not r.summary["horizon_declared"]:
        body.append(f'<section><p>{NO_HORIZON}</p></section>')
    notes = [("Baseline", r.meta.get("baseline")), ("Pay", r.meta.get("pay_source"))]
    body.append("<section><h2>How to read this</h2>" + "".join(f"<p><strong>{k}:</strong> {escape(str(v))}.</p>" for k, v in notes if v)
                + f"<p>Uncertainty is measured over {r.policy['block_hours']:g}-hour blocks, because answers judged by overlapping outcomes are right or "
                f"wrong together. Verdicts "
                f"are corrected for testing many miners at once (false discovery rate {_pct(r.policy['alpha'])}). “Can't tell” means the evidence "
                "is not strong enough either way. It does not mean a miner is bad, and nothing here shows intent.</p></section>")
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>PayTruth: {src}</title><style>{CSS}</style></head><body><main>{"".join(body)}</main><div id="tip"></div><script>{JS}</script></body></html>')
