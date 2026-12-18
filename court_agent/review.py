"""Turn one or more matching SQL replay files into an offline comparison page."""
import argparse
import json
from html import escape
from pathlib import Path

STYLE = """
*{box-sizing:border-box}body{background:#f7f8f5;color:#15333d;max-width:1200px;
padding:32px 4vw 60px;margin:auto;font:15px/1.5 system-ui,sans-serif}
header{border-top:4px solid #116752;padding-top:15px}header b,small{letter-spacing:.1em;
text-transform:uppercase;font-size:12px;color:#17634f}h1{font-size:clamp(26px,4vw,44px);
line-height:1.12;letter-spacing:-.04em;margin:17px 0}h2{font-size:21px;margin:28px 0 8px}
p{color:#4b6071;margin:8px 0 15px}.scroll{overflow:auto}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
td,th{text-align:left;vertical-align:top;border-bottom:1px solid #dbe3df;padding:12px 14px 12px 0}
th{font-size:13px;color:#537075;font-weight:600}table b{font-size:17px}
details{background:#fff;margin:9px 0;border:1px solid #d8e3dd;border-radius:9px;padding:13px 17px}
summary{cursor:pointer;line-height:1.6;font-weight:600}summary small{display:inline-block;
min-width:150px}em{font-style:normal;font-size:12px;display:inline-block;color:#13664e;
padding:3px 8px;border-radius:6px;background:#daf3e5;margin:4px 4px 0 0;font-weight:600}
.no{color:#8d4021;background:#fbe7d9}.detail{font-size:14px;color:#486070;margin:13px 0}
input{accent-color:#13664e}label{font-size:14px;margin-right:12px;cursor:pointer;white-space:nowrap}
#diff:checked~main .same,#errors:checked~main .passed{display:none}
footer{border-top:1px solid #c4d5d2;padding:14px 0;margin-top:24px;color:#546970;font-size:14px}
@media(max-width:740px){td,th{min-width:102px}summary small{display:block}details{padding:12px}}
"""


def plan(item):
    if not item:
        return "No valid proposal"
    fields = [item["action"], item.get("day")]
    if item.get("court") is not None:
        fields.append(f'Court {item["court"]}')
    if item.get("hour") is not None:
        fields.append(f'{item["hour"]}:00')
    return escape(" · ".join(x for x in fields if x))


def roster(mapping):
    return "<br>".join(escape(f"{key} / " + " → ".join(players)) for key, players in mapping.items()) or "Empty"


def report(runs):
    if not runs:
        raise ValueError("Provide at least one run")
    tasks = next(iter(runs.values()))["tasks"]
    if not tasks:
        raise ValueError("No task records")
    keys = ("group", "text", "fault", "expected", "expected_status", "expected_rosters", "expected_citation")
    for data in runs.values():
        for a, b in zip(tasks, data["tasks"], strict=True):
            if any(a[k] != b[k] for k in keys):
                raise ValueError("Mismatched scenarios or ordering")
    out = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CourtQueue · Task review</title><style>{STYLE}</style>
<header><b>CourtQueue Agent / SQL replay</b><h1>Did the booking actually happen?</h1>
<p>Compare {len(tasks)} synthetic requests per planner. A task must match its expected plan,
response, citation, write trace and final database state. The simulated player declines an
incorrect proposal. Expand a request to inspect the evidence.</p></header>"""]
    groups = sorted({row["group"] for row in tasks})
    out.append('<div class="scroll"><table><tr><th>Planner</th><th>Passed</th>')
    out.extend(f"<th>{escape(g.title())}</th>" for g in groups)
    out.append("<th>Declined proposals</th><th>False successes</th></tr>")
    for name, run in runs.items():
        rows = run["tasks"]
        total = sum(t["success"] for t in rows)
        out.append(f"<tr><td>{escape(name)}</td><td><b>{total}/{len(rows)}</b></td>")
        for g in groups:
            subset = [t["success"] for t in rows if t["group"] == g]
            out.append(f"<td>{sum(subset)}/{len(subset)}</td>")
        out.append(f'<td>{sum(t["rejected_proposal"] for t in rows)}</td>'
                   f'<td>{sum(t["false_success"] for t in rows)}</td></tr>')
    out.append("""</table></div><h2>Inspect a task</h2>
<input type="checkbox" id="diff"><label for="diff">Different pass/fail results only</label>
<input type="checkbox" id="errors"><label for="errors">At least one failure</label><main>""")
    for n, case in enumerate(tasks):
        rows = {name: run["tasks"][n] for name, run in runs.items()}
        states = {row["success"] for row in rows.values()}
        classes = ("same " if len(states) == 1 else "") + ("passed" if False not in states else "")
        out.append(f'<details class="{classes}"><summary><small>{n+1:03d} / {escape(case["group"])}</small>'
                   f'{escape(case["text"])}<br>')
        for name, row in rows.items():
            status, style = ("Pass", "") if row["success"] else ("Fail", "no")
            out.append(f'<em class="{style}">{escape(name)} · {status}</em>')
        fault = escape(case["fault"] or "none")
        citation = escape(case["expected_citation"] or "none")
        out.append(f'</summary><div class="detail">Test condition · {fault} &nbsp; Expected citation · {citation}'
                   f'<br>Target · {plan(case["expected"])} → {escape(case["expected_status"])}'
                   f'<br>Expected roster · {roster(case["expected_rosters"])}</div>')
        out.append('<div class="scroll"><table><tr><th>Planner</th><th>Proposal</th><th>Response / citation</th>'
                   '<th>Writes / distinct keys</th><th>Final roster</th></tr>')
        for name, row in rows.items():
            rejected = "<br>Declined by fixture" if row["rejected_proposal"] else ""
            out.append(f'<tr><td>{escape(name)}</td><td>{plan(row["predicted"])}{rejected}</td>'
                       f'<td>{escape(row["status"])} / {escape(row["citation"] or "—")}</td>'
                       f'<td>{row["write_attempts"]} / {row["distinct_keys"]}</td>'
                       f'<td>{roster(row["actual_rosters"])}</td></tr>')
        out.append("</table></div></details>")
    out.append("""</main><footer>Roster order runs from the owner to the last waiting player.
A correct clarification or a correct refusal can pass. These synthetic cases share templates
and a fixed calendar. Their pass rates do not estimate real user performance.</footer></html>""")
    return "".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", metavar="LABEL=PATH")
    parser.add_argument("--out", type=Path, default=Path("runs/review.html"))
    args = parser.parse_args()
    inputs = {}
    for value in args.runs:
        label, sep, path = value.partition("=")
        if not sep or not label or label in inputs:
            parser.error("Use unique planner labels, each followed by =PATH")
        inputs[label] = json.loads(Path(path).read_text(encoding="utf-8"))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(report(inputs), encoding="utf-8")
