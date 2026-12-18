"""Explicit opt-in. Use only a fresh, local CourtQueue test database."""
import os
import unittest
from datetime import date
from urllib.parse import urlparse

from court_agent.planner import RulesPlanner
from court_agent.service import Agent, Approval
from court_agent.store import HTTPStore

URL = os.getenv("COURT_TEST_URL")


@unittest.skipUnless(URL, "Set COURT_TEST_URL for a disposable local CourtQueue server")
class LiveTest(unittest.TestCase):
    def test_book_wait_retry_and_promote(self):
        self.assertIn(urlparse(URL).hostname, ("localhost", "127.0.0.1", "::1"))
        db = HTTPStore(URL)
        self.addCleanup(db.close)
        slot = "2027-06-07-1-19"
        self.assertEqual(db.read(slot), (), "Test slot must be clear")
        alice, bob = [
            Agent(db, RulesPlanner(), player=p, today=lambda: date(2027, 6, 6))
            for p in ("alice", "bob")
        ]

        def request(agent, action):
            verb = "Reserve" if action == "join" else "Cancel"
            review = agent.preview(f"{verb} court 1 tomorrow at 7pm.")
            self.assertEqual(review.status, "review")
            return Approval(action=action, slot=slot, token=review.token)

        a = request(alice, "join")
        b = request(bob, "join")
        self.assertEqual(alice.confirm(a).status, "booked")
        self.assertEqual(bob.confirm(b).status, "queued")
        self.assertEqual(bob.confirm(b).status, "queued")
        self.assertEqual(db.read(slot), ("alice", "bob"))
        self.assertEqual(alice.confirm(request(alice, "cancel")).status, "cancelled")
        self.assertEqual(bob.confirm(b).status, "booked")  # stale receipt, current owner
        self.assertEqual(bob.confirm(request(bob, "cancel")).status, "cancelled")
        self.assertEqual(db.read(slot), ())
