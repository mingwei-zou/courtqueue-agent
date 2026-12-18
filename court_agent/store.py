"""CourtQueue adapters. A roster contains its owner followed by the FIFO waitlist."""

import json
import re
import sqlite3
from contextlib import closing, contextmanager
from datetime import date
from pathlib import Path
from typing import Literal
from uuid import UUID

import httpx

Roster = tuple[str, ...]
Action = Literal["join", "cancel"]


class StoreFailure(Exception):
    """Unexpected response or storage failure."""


class Conflict(StoreFailure):
    """An idempotency key already belongs to another command."""


class Forbidden(StoreFailure):
    """The player has no entry to remove."""


class Unavailable(StoreFailure):
    """A transient failure. A mutation might already have committed."""


def check_slot(slot: str) -> None:
    if not isinstance(slot, str) or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}-[1-3]-(1[6-9]|2[01])", slot
    ):
        raise ValueError("Invalid slot")
    date.fromisoformat(slot[:10])


def _player(value):
    return isinstance(value, str) and re.fullmatch(r"[a-z0-9-]{1,40}", value)


def _validate(slot, action, player, key):
    check_slot(slot)
    if action not in ("join", "cancel") or not _player(player):
        raise ValueError("Invalid action or player")
    if not isinstance(key, str) or str(UUID(key)) != key.lower():
        raise ValueError("Expected a hyphenated UUID")
    return key.lower()


class SQLiteStore:
    """File-backed simulator. SQLite serializes writes across all slots."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path in ("", ":memory:"):
            raise ValueError("Use a database file shared across connections")
        with self._connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS ticket (
                    arrival INTEGER PRIMARY KEY, slot TEXT, player TEXT, UNIQUE(slot,player)
                );
                CREATE TABLE IF NOT EXISTS receipt (
                    player TEXT, key TEXT, command TEXT, result TEXT, PRIMARY KEY(player,key)
                );
            """)

    @contextmanager
    def _connection(self):
        try:
            with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
                yield db
        except sqlite3.OperationalError as exc:
            raise Unavailable("Database unavailable") from exc
        except sqlite3.Error as exc:
            raise StoreFailure("Database error") from exc

    @staticmethod
    def _players(db, slot):
        rows = db.execute("SELECT player FROM ticket WHERE slot=? ORDER BY arrival", (slot,))
        return tuple(row[0] for row in rows)

    def read(self, slot: str) -> Roster:
        check_slot(slot)
        with self._connection() as db:
            return self._players(db, slot)

    def snapshot(self) -> dict[str, Roster]:
        groups = {}
        with self._connection() as db:
            for slot, player in db.execute("SELECT slot,player FROM ticket ORDER BY arrival"):
                groups.setdefault(slot, []).append(player)
        return {slot: tuple(players) for slot, players in groups.items()}

    def change(self, slot: str, action: Action, player: str, key: str) -> Roster:
        key = _validate(slot, action, player, key)
        command = f"{slot}/{action}"
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            saved = db.execute(
                "SELECT command,result FROM receipt WHERE player=? AND key=?", (player, key)
            ).fetchone()
            if saved:
                if saved[0] != command:
                    raise Conflict("Key already used for a different request")
                result = saved[1]
            else:
                if action == "join":
                    db.execute("INSERT OR IGNORE INTO ticket(slot,player) VALUES (?,?)", (slot, player))
                    admitted = True
                else:
                    admitted = db.execute(
                        "DELETE FROM ticket WHERE slot=? AND player=?", (slot, player)
                    ).rowcount == 1
                result = json.dumps(self._players(db, slot)) if admitted else None
                db.execute("INSERT INTO receipt VALUES (?,?,?,?)", (player, key, command, result))
        # A denied cancellation also needs a durable receipt, even if the user later joins.
        if result is None:
            raise Forbidden("No entry for this player")
        return tuple(json.loads(result))

    def close(self) -> None:
        """Connections close after each operation."""


class HTTPStore:
    """Synchronous adapter for the Spring Boot API. Retry policy belongs to the caller."""

    def __init__(self, url: str, transport=None):
        self.client = httpx.Client(base_url=url, transport=transport, timeout=5, trust_env=False)

    def _request(self, method, path, **kwargs):
        try:
            response = self.client.request(method, path, **kwargs)
        except httpx.TransportError as exc:
            raise Unavailable("CourtQueue request failed") from exc
        if response.status_code == 403:
            raise Forbidden("No entry for this player")
        if response.status_code == 409:
            raise Conflict("Key already used for a different request")
        if response.status_code >= 500 or response.status_code in (408, 429):
            raise Unavailable("CourtQueue unavailable")
        if response.status_code != 200:
            raise StoreFailure(f"Unexpected HTTP status {response.status_code}")
        try:
            return response.json()
        except ValueError as exc:
            raise StoreFailure("Invalid CourtQueue JSON") from exc

    @staticmethod
    def _roster(slot, data):
        if isinstance(data, dict) and data.get("id") == slot and "owner" in data:
            owner, queue = data["owner"], data.get("queue")
            if isinstance(queue, list) and (owner is not None or not queue):
                players = (() if owner is None else (owner,)) + tuple(queue)
                if all(map(_player, players)) and len(set(players)) == len(players):
                    return players
        raise StoreFailure("Invalid CourtQueue slot response")

    def read(self, slot: str) -> Roster:
        check_slot(slot)
        day = self._request("GET", "/api/slots", params={"date": slot[:10]})
        if isinstance(day, list):
            matches = [s for s in day if isinstance(s, dict) and s.get("id") == slot]
            if len(matches) == 1:
                return self._roster(slot, matches[0])
        raise StoreFailure("Missing or ambiguous slot")

    def change(self, slot: str, action: Action, player: str, key: str) -> Roster:
        key = _validate(slot, action, player, key)
        data = self._request(
            "POST", f"/api/slots/{slot}/{action}",
            headers={"X-User": player, "Idempotency-Key": key},
        )
        return self._roster(slot, data)

    def close(self) -> None:
        self.client.close()
