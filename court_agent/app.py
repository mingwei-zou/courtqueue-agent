"""CLI and HTTP host. Persona, database and provider are selected by the operator."""
import argparse
import json
import os
import secrets
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from .planner import ChatPlanner, RulesPlanner
from .service import Agent, Approval, Result
from .store import HTTPStore, SQLiteStore


def planner_from_env():
    mode = os.getenv("COURT_PLANNER", "rules")
    if mode == "rules":
        return RulesPlanner()
    if mode == "chat":
        return ChatPlanner(os.environ["COURT_LLM_URL"], os.environ["COURT_MODEL"],
                           os.getenv("COURT_LLM_KEY", ""))
    if mode == "learned":
        from .learned import LearnedPlanner
        return LearnedPlanner(device=os.getenv("COURT_DEVICE", "cpu"))
    raise ValueError("COURT_PLANNER must be rules, learned or chat")


def from_env():
    url = os.getenv("COURT_URL")
    key = os.getenv("COURT_SECRET")
    if key and len(key) < 32:
        raise ValueError("Use at least 32 random characters for COURT_SECRET")
    return Agent(
        HTTPStore(url) if url else SQLiteStore(os.getenv("COURT_DB", "demo.sqlite")),
        planner_from_env(), player=os.getenv("COURT_PLAYER", "maya"),
        secret=key.encode() if key else secrets.token_bytes(32),
    )


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=512)


def create_app(agent=None):
    """Run with uvicorn court_agent.app:create_app --factory."""
    bot = agent or from_env()

    @asynccontextmanager
    async def lifespan(_):
        yield
        bot.store.close()

    app = FastAPI(title="CourtQueue Agent", lifespan=lifespan)
    counts, seconds, lock = Counter(), Counter(), Lock()

    def timed(stage, call, value):
        start = perf_counter()
        result = call(value)
        with lock:
            counts[stage, result.status] += 1
            seconds[stage] += perf_counter() - start
        return result

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        return Path(__file__).with_name("index.html").read_text(encoding="utf-8")

    @app.get("/health")
    def health():
        return {"planner": type(bot.planner).__name__, "backend": type(bot.store).__name__,
                "player": bot.player}

    @app.post("/preview")
    def preview(query: Query) -> Result:
        return timed("preview", bot.preview, query.text)

    @app.post("/confirm")
    def confirm(approval: Approval) -> Result:
        return timed("confirm", bot.confirm, approval)

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        with lock:
            lines = ["# TYPE court_requests_total counter"]
            for (stage, status), n in sorted(counts.items()):
                lines.append(f'court_requests_total{{stage="{stage}",status="{status}"}} {n}')
            lines.append("# TYPE court_seconds_total counter")
            for stage, total in sorted(seconds.items()):
                lines.append(f'court_seconds_total{{stage="{stage}"}} {total:.6f}')
            return "\n".join(lines) + "\n"

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("ask", help="Review a request in this terminal").add_argument("text")
    cmd.add_parser("serve").add_argument("--host", default="127.0.0.1")
    cmd.add_parser("mcp", help="Start the stdio MCP server")
    cmd.add_parser("evaluate").add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "serve":
        import uvicorn
        uvicorn.run(create_app(), host=args.host, port=8000)
    elif args.command == "evaluate":
        from .evaluate import evaluate
        result = evaluate(planner_from_env())
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["summary"], indent=2))
    else:
        bot = from_env()
        try:
            if args.command == "mcp":
                from .mcp_server import create_mcp
                create_mcp(bot).run(transport="stdio")
            else:
                reply = bot.preview(args.text)
                print(reply.message)
                if reply.status == "review" and input("Confirm [y/N] ").strip().casefold() == "y":
                    request = Approval(slot=reply.slot, action=reply.plan.action, token=reply.token)
                    print(bot.confirm(request).message)
        finally:
            bot.store.close()


if __name__ == "__main__":
    main()
