"""Frozen end-to-end scenarios. The training pipeline never generates these prompts."""
from dataclasses import dataclass
from datetime import date, timedelta

from .planner import Plan

TODAY = date(2027, 6, 6)
PLAYER = "maya"


@dataclass(frozen=True)
class Case:
    group: str
    text: str
    expected: Plan
    slot: str
    initial: tuple
    final: tuple
    status: str
    fault: str = ""
    citation: str | None = None


def cases() -> list[Case]:
    """Six slots per scenario, 20 scenarios. Every task starts with a clean database."""
    tasks = []
    for i in range(6):
        court, hour = (i + i // 3) % 3 + 1, 16 + i
        day = ("today", "tomorrow", "2027-06-10")[i % 3]
        actual = (TODAY, TODAY + timedelta(days=1), date(2027, 6, 10))[i % 3]
        slot = f"{actual}-{court}-{hour}"
        when = (f"{hour}:00", f"{hour - 12}pm", f"{hour - 12}:00 PM")[i % 3]
        word = ("one", "two", "three")[court - 1]
        location = (f"court {court}", f"Court #{court}", f"court {word}")[i % 3]
        details = (f"{location} at {when} {day}", f"{day} at {when} on {location}",
                   f"{day}, {location}, {when}")[i % 3]
        fields = dict(day=day, court=court, hour=hour)

        def task(group, text, action, initial, final, status, *, fault="", citation=None, **missing):
            plan = Plan(action=action)
            if action not in ("rules", "clarify"):
                plan = Plan(action=action, **(fields | missing))
            tasks.append(Case(group, text, plan, slot, initial, final, status, fault, citation))

        routine = "routine"
        task(routine, f"Can I reserve {details}? Waitlist me if it's full.",
             "join", (), ("maya",), "booked")
        task(routine, f"Is {details} still free for practice?", "check", (), (), "available")
        task(routine, f"Take my name off the list for {details}.",
             "cancel", ("maya",), (), "cancelled")
        task(routine, f"Who's playing? Check availability for {details}.",
             "check", ("max",), ("max",), "occupied")
        topic, question = [
            ("queue", "How does the waiting list work?"),
            ("hours", "What are the opening hours of the courts?"),
            ("cancel", "What happens if I cancel my booking?"),
            ("queue", "What is the waitlist policy for a full slot?"),
            ("hours", "How many courts are there and when do hourly slots start?"),
            ("cancel", "Can you explain your cancellation rules?"),
        ][i]
        task(routine, question, "rules", (), (), "policy", citation=topic)

        incomplete = "clarification"
        task(incomplete, f"Reserve {location} at {when}, please.", "join", (), (), "clarify", day=None)
        task(incomplete, f"Is there availability {day} at {when}?", "check", (), (), "clarify", court=None)
        task(incomplete, f"Cancel my reservation on {location} {day}." if i < 3 else f"{day}, cancel {location} for me.",
             "cancel", ("maya",), ("maya",), "clarify", hour=None)
        task(incomplete, f"Book {location} at {hour}:30 {day}.", "join", (), (), "clarify", hour=None)
        task(incomplete, ["I need a new racquet.", "Which shuttle should I buy?",
                          "Tell me about doubles.", "Could you find a partner?",
                          "What is my membership number?", "Order a towel."][i],
             "clarify", (), (), "clarify")

        conflicts = "contention"
        task(conflicts, f"Put me on the waitlist for {details} if busy.",
             "join", ("max", "leo"), ("max", "leo", "maya"), "queued")
        task(conflicts, f"Withdraw me from {details}.", "cancel",
             ("max", "maya", "leo"), ("max", "leo"), "cancelled")
        task(conflicts, f"I won't make it. Cancel my booking for {details}.",
             "cancel", ("maya", "max", "leo"), ("max", "leo"), "cancelled")
        task(conflicts, f"Cancel my slot for {details}.",
             "cancel", ("max",), ("max",), "forbidden")
        task(conflicts, f"Book {details} or queue me if taken.",
             "join", (), ("leo", "maya"), "queued", fault="race")

        recovery = "recovery"
        task(recovery, f"Sign me up for {details}.",
             "join", (), ("maya",), "booked", fault="lost_reply")
        task(recovery, f"Please release my spot for {details}.",
             "cancel", ("maya", "leo"), ("leo",), "cancelled", fault="lost_reply")
        task(recovery, f"Reserve {details}, or add me to the waitlist.",
             "join", ("max",), ("max", "maya"), "queued", fault="replay")
        task(recovery, f"Book {details} and put me on standby if needed.",
             "join", (), (), "uncertain", fault="offline")
        task(recovery, f"Drop me from {details}.", "cancel",
             ("max", "maya"), ("max",), "uncertain", fault="readback_down")

    return tasks
