import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import httpx

from court_agent.store import (
    Conflict, Forbidden, HTTPStore, SQLiteStore, StoreFailure, Unavailable, check_slot,
)

SLOT = "2027-06-07-1-16"
BOOKED = {"id": SLOT, "court": 1, "start": "16:00", "owner": "maya", "queue": ["leo"]}


class LocalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.db"
        self.store = SQLiteStore(self.path)

    def test_replay_after_promotion_and_restart(self):
        old, denied = str(uuid4()), str(uuid4())
        with self.assertRaises(Forbidden):
            self.store.change(SLOT, "cancel", "leo", denied)
        self.store.change(SLOT, "join", "maya", old)
        self.store.change(SLOT, "join", "leo", old)
        self.store.change(SLOT, "cancel", "maya", str(uuid4()))
        reopened = SQLiteStore(self.path)
        self.assertEqual(("maya",), reopened.change(SLOT, "join", "maya", old.upper()))
        with self.assertRaises(Conflict):
            reopened.change(SLOT, "cancel", "maya", old)
        with self.assertRaises(Forbidden):
            reopened.change(SLOT, "cancel", "leo", denied)
        self.assertEqual({SLOT: ("leo",)}, reopened.snapshot())

    def test_concurrent_joins_and_replays(self):
        batch = [(f"user-{i}", str(uuid4())) for i in range(12)]
        barrier = Barrier(len(batch) * 2, timeout=10)

        def join(pair):
            barrier.wait()
            return self.store.change(SLOT, "join", *pair)

        with ThreadPoolExecutor(max_workers=barrier.parties) as pool:
            replies = list(pool.map(join, batch * 2))
        self.assertEqual(replies[:12], replies[12:])
        players = self.store.read(SLOT)
        self.assertCountEqual(players, [user for user, key in batch])
        self.assertEqual(players[1:], self.store.change(SLOT, "cancel", players[0], str(uuid4())))

    def test_invalid_commands(self):
        for slot in ("2027-02-29-1-18", "2027-06-07-0-19", "2027-06-07-2-22", SLOT + "/cancel"):
            self.assertRaises(ValueError, check_slot, slot)
        for args in (("join", "a\n", str(uuid4())), ("join", "a", "abc"), ("delete", "a", str(uuid4()))):
            self.assertRaises(ValueError, self.store.change, SLOT, *args)
        self.assertEqual({}, self.store.snapshot())


class RemoteTests(unittest.TestCase):
    def adapter(self, handler):
        store = HTTPStore("http://court.test:8080/", httpx.MockTransport(handler))
        self.addCleanup(store.close)
        return store

    def test_wire_contract(self):
        key = str(uuid4())

        def handle(req):
            if req.method == "GET":
                self.assertEqual("/api/slots?date=2027-06-07", req.url.raw_path.decode())
                return httpx.Response(200, json=[BOOKED])
            self.assertEqual("POST", req.method)
            self.assertEqual(f"/api/slots/{SLOT}/join", req.url.path)
            self.assertEqual("leo", req.headers["X-User"])
            self.assertEqual(key, req.headers["Idempotency-Key"])
            return httpx.Response(200, json=BOOKED)

        store = self.adapter(handle)
        self.assertEqual(("maya", "leo"), store.read(SLOT))
        self.assertEqual(("maya", "leo"), store.change(SLOT, "join", "leo", key))

    def test_denials_and_faults(self):
        for status, error in ((403, Forbidden), (409, Conflict), (500, Unavailable), (400, StoreFailure)):
            store = self.adapter(lambda request: httpx.Response(status))
            self.assertRaises(error, store.change, SLOT, "cancel", "leo", str(uuid4()))
        for body in ([], [BOOKED, BOOKED], [dict(BOOKED, owner=None)], [dict(BOOKED, queue=["maya"])]):
            store = self.adapter(lambda request: httpx.Response(200, json=body))
            self.assertRaises(StoreFailure, store.read, SLOT)

    def test_no_automatic_write_retries(self):
        attempts = []

        def handle(request):
            attempts.append(request)
            raise httpx.ReadTimeout("lost reply")

        store = self.adapter(handle)
        self.assertRaises(Unavailable, store.change, SLOT, "join", "maya", str(uuid4()))
        self.assertEqual(1, len(attempts))
