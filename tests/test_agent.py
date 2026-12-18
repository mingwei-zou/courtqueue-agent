import asyncio
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import AsyncMock, Mock

import httpx
from fastapi.testclient import TestClient

from court_agent.app import create_app
from court_agent.benchmark import cases
from court_agent.evaluate import evaluate
from court_agent.loadtest import run
from court_agent.mcp_server import create_mcp
from court_agent.planner import ChatPlanner, Plan, RulesPlanner
from court_agent.service import Agent, Approval
from court_agent.store import SQLiteStore

TEXT = "Reserve court 1 at 7 PM tomorrow."
SLOT = "2027-06-07-1-19"


class AgentTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = SQLiteStore(Path(tmp.name) / "test.db")
        self.now = 511
        self.agent = Agent(self.db, RulesPlanner(), secret=b"fixture", clock=lambda: self.now,
                           today=lambda: date(2027, 6, 6))

    def test_two_step_and_privacy(self):
        with TestClient(create_app(self.agent)) as c:
            self.assertIn("Book or queue", c.get("/").text)
            self.assertEqual(c.get("/health").json()["player"], "maya")
            self.assertEqual(c.post("/preview", json={"text": TEXT, "player": "max"}).status_code, 422)
            review = c.post("/preview", json={"text": TEXT}).json()
            self.assertEqual(review["status"], "review")
            self.assertIn("waitlist", review["message"])
            self.assertEqual(self.db.snapshot(), {})
            approval = dict(token=review["token"], action="join", slot=SLOT)
            for _ in range(2):
                self.assertEqual(c.post("/confirm", json=approval).json()["status"], "booked")
            self.assertEqual(self.db.snapshot(), {SLOT: ("maya",)})
            metrics = c.get("/metrics").text
            self.assertIn('status="booked"} 2', metrics)
            self.assertNotIn(review["token"], metrics)
            self.assertNotIn("maya", metrics)

    def test_token_scope_and_expiration(self):
        review = self.agent.preview(TEXT)
        confirmation = Approval(slot=SLOT, action="join", token=review.token)
        for changes in ({"action": "cancel"}, {"slot": SLOT[:-2] + "20"}, {"token": "junk"}):
            self.assertEqual(self.agent.confirm(confirmation.model_copy(update=changes)).status, "rejected")
        other = Agent(self.db, RulesPlanner(), player="leo", secret=b"fixture", clock=lambda: self.now)
        self.assertEqual(other.confirm(confirmation).status, "rejected")
        self.now += 301
        self.assertEqual(self.agent.confirm(confirmation).status, "rejected")
        self.assertEqual(self.db.snapshot(), {})

    def test_constraints_never_silently_relaxed(self):
        for text in (
            "Book court 1 at 7pm tomorrow without joining the waitlist.",
            "Book court 1 tomorrow at 7pm only if it is free.",
            "Reserve court 1 today at 19:00, don't waitlist me.",
            "Cancel Leo's booking on court 1 tomorrow at 7pm.",
            "Book court 1 tomorrow at 7PM or 8PM.",
            "Book court 1 or court 3 tomorrow at 7pm.",
            "Reserve court 1 tomorrow at 7:30pm.",
            "Book court 1 tomorrow at 7am.",
            "Reserve court 1 at 19:00 on 2027-02-30.",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.agent.preview(text).status, "clarify")
        self.assertEqual(self.db.snapshot(), {})

    def test_backend_forbids_cancel_when_other_person_owns_slot(self):
        self.db.change(SLOT, "join", "leo", "00000000-0000-4000-8000-000000000000")
        proposal = self.agent.preview("Cancel my spot on court 1 tomorrow at 7pm.")
        self.assertEqual(self.agent.confirm(Approval(slot=SLOT, action="cancel", token=proposal.token)).status,
                         "forbidden")
        self.assertEqual(self.db.snapshot(), {SLOT: ("leo",)})

    def test_untrusted_provider_input(self):
        real = Plan(action="join", day="tomorrow", hour=19, court=1).model_dump()

        def planner(response):
            def chat(req):
                body = json.loads(req.content)
                self.assertEqual(req.url.path, "/v1/chat/completions")
                self.assertEqual(body["messages"][-1]["content"], TEXT)
                self.assertTrue(body["response_format"]["json_schema"]["strict"])
                return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(response)}}]})
            return ChatPlanner("http://model.test/v1", "mock", transport=httpx.MockTransport(chat))

        for malicious in (dict(real, player="leo"), dict(real, hour=12), dict(real, action="execute_sql")):
            self.agent.planner = planner(malicious)
            self.assertEqual(self.agent.preview(TEXT).status, "planner_error")
        self.agent.planner = planner(dict(real, court=2))
        self.assertEqual(self.agent.preview(TEXT).status, "clarify")
        self.agent.planner = planner(real)
        self.assertEqual(self.agent.preview(TEXT).status, "review")
        self.assertEqual(self.db.snapshot(), {})

    def test_mcp_elicitation_and_read_tools(self):
        async def interaction():
            mcp = create_mcp(self.agent)
            tools = {t.name: t for t in await mcp.list_tools()}
            self.assertEqual(set(tools), {"court_request", "court_rules", "check_slot_status"})
            self.assertTrue(tools["court_rules"].annotations.readOnlyHint)
            contents = await mcp.call_tool("court_rules", {"question": "How does the waitlist work?"})
            self.assertEqual(json.loads(contents[0].text)["source"], "queue")
            for action, consent, status in (("decline", None, "declined"), ("accept", False, "declined"),
                                             ("accept", True, "booked")):
                ctx = Mock()
                ctx.elicit = AsyncMock(return_value=SimpleNamespace(
                    action=action, data=SimpleNamespace(approve=consent)))
                from unittest.mock import patch
                with patch.object(mcp, "get_context", return_value=ctx):
                    contents = await mcp.call_tool("court_request", {"text": TEXT})
                result = json.loads(contents[0].text)
                self.assertEqual(result["status"], status)
                self.assertNotIn("token", result)
                if status == "declined":
                    self.assertEqual(self.db.snapshot(), {})
        asyncio.run(interaction())

    def test_benchmark_gold_and_rules(self):
        table = {case.text: case.expected for case in cases()}
        self.assertEqual(len(table), 120)
        gold = evaluate(Mock(plan=table.__getitem__))["summary"]
        self.assertEqual(gold["success"], 120)
        report = evaluate(RulesPlanner())
        self.assertEqual(report["summary"]["false_success"], 0)
        self.assertGreaterEqual(report["summary"]["success"], 114)
        self.assertEqual(sum(t["fault"] == "lost_reply" and t["trace_ok"] for t in report["tasks"]), 12)

    def test_incomplete_stream_is_an_error(self):
        def stream(req):
            return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
        with httpx.Client(base_url="http://llm.test/v1", transport=httpx.MockTransport(stream)) as c:
            result = run(c, 2, 1, model="mock")
            self.assertEqual(result["errors"], 2)
            self.assertIsNone(result["completion_tokens_per_second"])
