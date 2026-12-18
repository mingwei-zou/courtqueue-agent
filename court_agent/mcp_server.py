"""Expose the same State/Approval boundary over stdio, with client elicitation."""
from asyncio import to_thread

from mcp.server.fastmcp import Context, FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from .service import Approval, POLICY, retrieve
from .store import check_slot


class Consent(BaseModel):
    approve: bool = Field(description="Approve this exact operation, including waitlisting on a full slot?")


def create_mcp(agent):
    server = FastMCP("CourtQueue")
    read_only = ToolAnnotations(readOnlyHint=True)

    @server.tool(annotations=read_only)
    def check_slot_status(slot: str) -> dict:
        """Read current availability of one slot, e.g. 2027-06-07-1-19."""
        check_slot(slot)
        roster = agent.store.read(slot)
        return {"slot": slot, "available": not roster, "waiting": max(0, len(roster) - 1)}

    @server.tool(annotations=read_only)
    def court_rules(question: str) -> dict:
        """Retrieve a short passage on hours, cancellations or waitlist priority."""
        hit = retrieve(question)
        return {"source": hit, "answer": POLICY[hit][1] if hit else "Please narrow the topic."}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True))
    async def court_request(text: str, ctx: Context) -> dict:
        """Check or change the host's own slot. A change requires interactive consent."""
        if not 1 <= len(text) <= 512:
            raise ValueError("Use 1–512 characters")
        review = await to_thread(agent.preview, text)
        if review.status != "review":
            return review.model_dump(exclude_none=True)
        # If elicitation is unsupported or cancelled, no call reaches confirm().
        answer = await ctx.elicit(message=review.message, schema=Consent)
        if answer.action != "accept" or not answer.data or not answer.data.approve:
            return {"status": "declined", "message": "No change made."}
        approval = Approval(token=review.token, action=review.plan.action, slot=review.slot)
        result = await to_thread(agent.confirm, approval)
        return result.model_dump(exclude_none=True)

    return server
