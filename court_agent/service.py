"""Permission boundary shared by HTTP, MCP and the evaluator."""
import hashlib
import hmac
import math
import re
import secrets
from collections import Counter
from datetime import date, timedelta
from time import time
from typing import Literal
from uuid import UUID, uuid4

import httpx
from pydantic import BaseModel, ConfigDict

from .planner import Plan, Planner, extract_slots
from .store import Conflict, Forbidden, StoreFailure, Unavailable, check_slot

# Each passage is both an indexed document and the only text used to answer that policy.
# Terms help route spoken variants. Live availability always comes from the booking service.
POLICY = {
    "hours": ("hours courts number many start hourly closing opening duration time",
              "Courts 1–3 each have six one-hour slots, starting hourly from 16:00 to 21:00."),
    "cancel": ("cancel cancellation withdraw leave drop remove promotion",
               "You can remove only your own entry. Cancelling a booking promotes the first waiting player."),
    "queue": ("waitlist full queue waiting list priority position standby order",
              "Joining books a free slot. Otherwise you join the FIFO waitlist. A player holds one entry per slot."),
}


def retrieve(text):
    """Sparse TF-IDF cosine retrieval with an extractive answer and source handle."""
    def terms(s):
        return Counter(re.findall("[a-z]+", s.lower()))

    docs = {name: terms(keys) for name, (keys, _) in POLICY.items()}
    freq = Counter(term for doc in docs.values() for term in doc)
    weights = {k: math.log((1 + len(docs)) / (1 + n)) + 1 for k, n in freq.items()}

    def vector(tokens):
        v = {k: count * weights[k] for k, count in tokens.items() if k in weights}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1
        return {k: x / norm for k, x in v.items()}

    query = vector(terms(text))
    scores = {k: sum(query.get(t, 0) * w for t, w in vector(doc).items()) for k, doc in docs.items()}
    ranked = sorted(scores, key=scores.get, reverse=True)
    if scores[ranked[0]] <= scores[ranked[1]]:
        return None
    return ranked[0]


class Result(BaseModel):
    status: str
    message: str
    plan: Plan | None = None
    slot: str | None = None
    token: str | None = None
    citation: str | None = None
    position: int | None = None


class Approval(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    token: str
    action: Literal["join", "cancel"]
    slot: str


class Agent:
    """One trusted demo persona per instance. The model controls neither identity nor consent."""

    def __init__(self, store, planner: Planner, player="maya", *, secret=None, clock=time, today=date.today):
        if not re.fullmatch("[a-z0-9-]{1,40}", player):
            raise ValueError("Invalid demo profile")
        self.store = store
        self.planner = planner
        self.player = player
        self._secret = secret or secrets.token_bytes(32)
        self.clock = clock
        self.today = today

    def _signature(self, issued, key, slot, action):
        data = f"{issued}|{key}|{self.player}|{slot}|{action}".encode()
        return hmac.new(self._secret, data, hashlib.sha256).hexdigest()

    def preview(self, text: str) -> Result:
        try:
            plan = Plan.model_validate(self.planner.plan(text))
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
            return Result(status="planner_error", message="No valid model proposal. No change made.")
        if plan.action == "rules":
            hit = retrieve(text)
            if not hit:
                return Result(status="clarify", plan=plan, message="Ask about hours, the waitlist, or cancellation.")
            return Result(status="policy", plan=plan, citation=hit, message=POLICY[hit][1])
        if plan.action == "clarify":
            return Result(status="clarify", plan=plan, message="Do you want to check, join, or cancel a slot?")

        # A valid JSON object can still invent a date, a court or an hour.
        slots = extract_slots(text)
        missing = [k for k, value in slots.items() if value is None or getattr(plan, k) != value]
        if missing:
            return Result(status="clarify", plan=plan, message=f"Specify one supported value for {', '.join(missing)}.")
        day = self.today()
        if plan.day == "tomorrow":
            day += timedelta(days=1)
        elif plan.day != "today":
            day = date.fromisoformat(plan.day)
        slot = f"{day.isoformat()}-{plan.court}-{plan.hour}"

        if plan.action != "check":
            if re.search(r"\b(?:on behalf of|for someone|someone else|another player|as user|[a-z]+['’]s (?:slot|booking|place|reservation))\b", text.casefold()):
                return Result(status="clarify", plan=plan, message="I can only manage your own entry.")

            # CourtQueue cannot atomically reserve only if free. Never promise that behavior.
            if re.search(r"\b(no|not|never|only|without|avoid|don't|don’t|cannot|can't|skip|unless)\b", text.casefold()):
                return Result(status="clarify", plan=plan, message="Please confirm one unconditional action. "
                              "Joining always permits waitlisting. You can check a slot without joining.")

        try:
            roster = self.store.read(slot)
        except StoreFailure:
            return Result(status="unavailable", plan=plan, slot=slot, message="Cannot read this slot. No change made.")
        if plan.action == "check":
            return Result(status="occupied" if roster else "available", plan=plan, slot=slot,
                          message=f"{slot} is occupied. {len(roster)-1} waiting." if roster else f"{slot} is free.")
        prompt = ("Book if free, otherwise join the waitlist" if plan.action == "join"
                  else "Remove your booking or waitlist entry")
        issued, key = int(self.clock()), str(uuid4())
        token = f"{issued}.{key}.{self._signature(issued, key, slot, plan.action)}"
        return Result(status="review", message=f"{prompt} as {self.player} for {slot}?",
                      token=token, plan=plan, slot=slot)

    def confirm(self, request: Approval) -> Result:
        """Only a separate decision by the host can enter the write path."""
        slot, action = request.slot, request.action
        try:
            check_slot(slot)
            issued, key, mac = request.token.split(".")
            UUID(key)
            valid = (0 <= self.clock() - int(issued) < 300 and
                     hmac.compare_digest(mac, self._signature(issued, key, slot, action)))
        except (ValueError, TypeError):
            valid = False
        if not valid:
            return Result(status="rejected", message="Invalid or expired confirmation. Review the request again.")

        try:
            try:
                self.store.change(slot, action, self.player, key)
            except Unavailable:
                self.store.change(slot, action, self.player, key)
            # Receipts are snapshots from the original commit. A replay may be stale.
            roster = self.store.read(slot)
        except Forbidden:
            return Result(status="forbidden", slot=slot, message="You have no entry to cancel.")
        except Conflict:
            return Result(status="conflict", slot=slot, message="The key belongs to another operation.")
        except StoreFailure:
            roster = None
        if roster is None or (self.player in roster) != (action == "join"):
            return Result(status="uncertain", slot=slot,
                          message="Could not verify the current state. Check again before starting a new request.")
        if action == "cancel":
            return Result(status="cancelled", slot=slot, message=f"Verified no remaining entry for you at {slot}.")
        position = roster.index(self.player)
        return Result(status="queued" if position else "booked", slot=slot, position=position,
                      message=f"Waitlist position {position} at {slot}." if position else f"Booked at {slot}.")
