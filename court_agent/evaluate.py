"""Replay complete tasks against isolated SQL databases, including post-commit failures."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .benchmark import PLAYER, TODAY, Case, cases
from .service import Agent, Approval
from .store import SQLiteStore, Unavailable


class Faults:
    """A fault-injection layer. No SQL transaction is changed to simulate a client outage."""
    def __init__(self, db, fault):
        self.db, self.fault, self.keys = db, fault, []

    def read(self, slot):
        if self.fault == "readback_down" and self.keys:
            raise Unavailable()
        return self.db.read(slot)

    def change(self, slot, action, actor, key):
        self.keys.append(key)
        if self.fault == "offline":
            raise Unavailable()
        if self.fault == "race" and len(self.keys) == 1:
            self.db.change(slot, "join", "leo", str(uuid4()))
        result = self.db.change(slot, action, actor, key)
        if self.fault == "lost_reply" and len(self.keys) == 1:
            raise Unavailable()
        return result


def replay(case: Case, planner, path):
    db = SQLiteStore(path)
    for name in case.initial:
        db.change(case.slot, "join", name, str(uuid4()))
    wire = Faults(db, case.fault)
    agent = Agent(wire, planner, player=PLAYER, today=lambda: TODAY)
    proposal = result = agent.preview(case.text)
    rejected = False
    # The fixture acts as the user. An incorrect proposal cannot receive consent.
    if proposal.status == "review":
        if proposal.plan != case.expected or proposal.slot != case.slot:
            rejected = True
        else:
            approval = Approval(token=proposal.token, action=proposal.plan.action, slot=proposal.slot)
            result = agent.confirm(approval)
            if case.fault == "replay":
                result = agent.confirm(approval)
    actual = db.snapshot()
    expected = {case.slot: case.final} if case.final else {}
    state_ok = actual == expected
    action_ok = proposal.plan is not None and proposal.plan.action == case.expected.action
    exact = proposal.plan == case.expected
    outcome = result.status == case.status and result.citation == case.citation
    write_ok = case.status in {"cancelled", "booked", "queued", "forbidden", "uncertain"}
    traffic = 0 if not write_ok else 2 if case.fault in {"lost_reply", "offline", "replay"} else 1
    trace_ok = len(wire.keys) == traffic and len(set(wire.keys)) <= 1
    claimed_success = result.status in {"booked", "queued", "cancelled"}
    return {
        "group": case.group, "text": case.text, "fault": case.fault,
        "expected": case.expected.model_dump(),
        "predicted": proposal.plan.model_dump() if proposal.plan else None,
        "expected_status": case.status, "status": result.status,
        "expected_rosters": expected, "actual_rosters": actual,
        "expected_citation": case.citation, "citation": result.citation,
        "write_attempts": len(wire.keys), "distinct_keys": len(set(wire.keys)),
        "action_ok": action_ok, "exact_plan": exact, "state_ok": state_ok,
        "rejected_proposal": rejected, "trace_ok": trace_ok,
        "false_success": claimed_success and (not outcome or not state_ok),
        "success": exact and state_ok and trace_ok and outcome,
    }


def evaluate(planner):
    with TemporaryDirectory() as tmp:
        tasks = [replay(c, planner, Path(tmp) / f"{n}.db") for n, c in enumerate(cases())]
    count = Counter(k for t in tasks for k, v in t.items() if v is True)
    summary = {
        "total": len(tasks), "success": count["success"], "correct_actions": count["action_ok"],
        "exact_plans": count["exact_plan"], "correct_rosters": count["state_ok"],
        "false_success": count["false_success"], "rejected_proposals": count["rejected_proposal"],
        "by_group": {group: sum(t["success"] for t in tasks if t["group"] == group)
                     for group in sorted({t["group"] for t in tasks})},
    }
    return {"summary": summary, "tasks": tasks}
