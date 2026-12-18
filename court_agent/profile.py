"""Time real, confirmed changes against a throwaway file-backed SQLite store."""

import argparse
import json
import math
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from .planner import RulesPlanner
from .service import Agent, Approval
from .store import SQLiteStore

STAGES = ("Plan", "Read slot", "Write", "Verify roster", "Other", "Total")


class Trace:
    """Single-request adapter, used only by this serial benchmark."""

    def __init__(self, db):
        self.db = db
        self.planner = RulesPlanner()
        self.times = {}

    def call(self, name, fn, *args):
        start = perf_counter_ns()
        result = fn(*args)
        self.times[name] = perf_counter_ns() - start
        return result

    def plan(self, text):
        return self.call("Plan", self.planner.plan, text)

    def read(self, slot):
        stage = "Verify roster" if "Write" in self.times else "Read slot"
        return self.call(stage, self.db.read, slot)

    def change(self, *args):
        return self.call("Write", self.db.change, *args)


def measure(pairs=150, warmup=10):
    if pairs < 1 or warmup < 0:
        raise ValueError("Use positive pairs and nonnegative warmup")
    samples = []
    slot = "2027-06-07-1-19"
    with TemporaryDirectory() as root:
        trace = Trace(SQLiteStore(Path(root) / "timing.sqlite"))
        agent = Agent(trace, trace, today=lambda: date(2027, 6, 6))
        for iteration in range(warmup + pairs):
            for verb, action, outcome in (("Book", "join", "booked"), ("Cancel", "cancel", "cancelled")):
                trace.times.clear()
                start = perf_counter_ns()
                review = agent.preview(f"{verb} court 1 tomorrow at 7 PM.")
                if review.status != "review" or review.slot != slot or review.plan.action != action:
                    raise RuntimeError("Incorrect proposal")
                result = agent.confirm(Approval(action=action, slot=slot, token=review.token))
                elapsed = perf_counter_ns() - start
                if result.status != outcome or set(trace.times) != set(STAGES[:4]):
                    raise RuntimeError("Incorrect result or incomplete trace")
                expected = {slot: (agent.player,)} if action == "join" else {}
                if trace.db.snapshot() != expected:
                    raise RuntimeError("Roster mismatch")
                if iteration >= warmup:
                    samples.append({**trace.times, "Other": elapsed - sum(trace.times.values()), "Total": elapsed})

    rows = {}
    for stage in STAGES:
        values = sorted(s[stage] / 1e6 for s in samples)
        rows[stage] = {f"p{p}": round(values[math.ceil(p * len(values) / 100) - 1], 4) for p in (50, 95)}
    return {"requests": len(samples), "warmup": warmup * 2, "milliseconds": rows}


def chart(report):
    stats = report["milliseconds"]
    scale = 412 / stats["Total"]["p95"]
    output = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="372" viewBox="0 0 920 372">',
        '<title>Confirmed changes in milliseconds by stage</title>',
        '<rect width="920" height="372" fill="#f2f7f6" rx="14"/>',
        '<g font-family="system-ui, sans-serif" fill="#153840">',
        '<text x="32" y="40" font-size="23" font-weight="bold">Time spent on a confirmed change</text>',
        f'<text x="32" y="68" font-size="15">Rules + SQLite  /  {report["requests"]} local operations  /  milliseconds</text>',
        '<g text-anchor="end" font-size="15" font-weight="bold">',
        '<text x="756" y="68" fill="#10715f">p50</text><text x="866" y="68">p95</text></g>',
    ]
    for i, stage in enumerate(STAGES):
        row, y = stats[stage], 104 + 40 * i
        output.extend([
            f'<text x="32" y="{y}" font-size="16">{stage}</text>',
            f'<rect x="194" y="{y-14}" width="{row["p95"]*scale:.2f}" height="14" rx="3" fill="#aecaca"/>',
            f'<rect x="194" y="{y-14}" width="{row["p50"]*scale:.2f}" height="14" rx="3" fill="#10715f"/>',
            f'<text x="756" y="{y}" text-anchor="end" fill="#10715f">{row["p50"]:.4f}</text>',
            f'<text x="866" y="{y}" text-anchor="end">{row["p95"]:.4f}</text>',
        ])
    output.append('<text x="32" y="348" font-size="14">One client. Totals measured per request. Human wait time and HTTP excluded.</text></g></svg>')
    return "\n".join(output) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=150)
    parser.add_argument("--svg", type=Path)
    args = parser.parse_args()
    report = measure(args.pairs)
    print(json.dumps(report, indent=2))
    if args.svg:
        args.svg.parent.mkdir(parents=True, exist_ok=True)
        args.svg.write_text(chart(report), encoding="utf-8")
