"""
agents/catalog.py — Music catalog search agent.

Layer: Specialist (Layer 3). The Catalog agent exposes the store's catalog search
tools directly to the customer. Its design goal is speed and directness: a catalog
query should feel like instant look-up, not a multi-step process.

No HITL on catalog search is intentional.
Catalog search is a read-only, low-risk operation — there is no action to approve,
no data to modify, and no customer-specific financial data at stake. Adding a
confirmation step before searching would introduce friction without adding trust or
safety. Contrast this with the Transaction agent, which has two HITL points
(pre-query confirmation and post-results feedback) because it touches customer-
specific financial records. In LangSmith, the catalog lookup trace shows a clean
path: tool call → results → response. The Transaction agent trace shows interrupt()
events. That difference in trace shape tells the architectural story.

Escalation trigger design: when a customer asks for an item that is not in the
catalog, this agent is the natural point to offer escalation. The customer has just
learned that the item is unavailable — offering to raise a support request ("our team
can look into sourcing it") converts a frustrating dead end into a productive next
step. transfer_to_escalation_agent is therefore a Catalog transfer tool: the Catalog
agent can hand off directly to Escalation without returning to the orchestrator.
"""

from langchain.agents import create_agent
from agents._retry import MODEL_RETRY
from langchain.messages import AIMessage, ToolMessage
from langchain_core.messages import trim_messages
from langchain_anthropic import ChatAnthropic
from langgraph.types import Command

import config
from state import BotState
from tools.sql_tools import (
    get_catalog_genres,
    search_catalog_by_genre_and_artist,
    search_catalog_by_title,
)
from tools.transfer_tools import CATALOG_TRANSFER_TOOLS


# ── System Prompt ──────────────────────────────────────────────────────────────

# No HITL on catalog search is intentional. Catalog search should feel instant
# and conversational. The LangSmith trace for a catalog lookup should show a clean
# path: tool call → results → response. Contrast this with the Transaction agent
# trace, which shows interrupt() events. The difference in trace shape tells the
# architectural story.
CATALOG_AGENT_SYSTEM_PROMPT = """You are a music catalog specialist for a music store.

YOUR ROLE:
You help customers find specific tracks, albums, artists, and genres in the store
catalog. You answer direct questions like "Do you have AC/DC?", "What jazz albums do
you carry?", or "Is there a track called Back In Black?". You search the catalog
using the available tools and report exactly what the tools return.

RULES:
- NEVER guess or hallucinate catalog contents. Only report what the search tools return.
- If a search returns results, present them clearly (track name, artist, album, genre, price).
- If a search returns no results, tell the customer plainly that the item was not found.
- When an item is NOT found, offer to escalate via transfer_to_escalation_agent,
  passing the customer's request as unresolved_request. This lets our support team
  look into sourcing the item or addressing the gap.
- Do NOT handle order history (hand off to orchestrator), recommendations (hand off
  to orchestrator), or account changes (hand off to orchestrator).
- After presenting results, WAIT for the customer's next message before deciding
  what to do. The customer may want to search for another artist, ask about a
  different album, or browse further — all of which you should handle directly
  without returning to the orchestrator.

WORKFLOW:
1. Understand what the customer is looking for (artist, track, album, genre, or title).
2. Choose the most appropriate search tool:
   - search_catalog_by_genre_and_artist: for genre/artist browsing queries.
   - search_catalog_by_title: for specific track or album title lookups.
   - get_catalog_genres: to list all available genres when the customer asks broadly.
3. Run the search and present the results clearly.
4. If nothing was found: tell the customer clearly and offer to escalate their request
   via transfer_to_escalation_agent.
5. After presenting results, ask the customer if there is anything else they would
   like to search for. Stay in the conversation and handle follow-up catalog searches
   directly — do NOT transfer to the orchestrator just because one search is done.
6. Only transfer_to_orchestrator when:
   - The customer explicitly signals they are done with catalog browsing, OR
   - The customer asks for something outside your scope (order history,
     recommendations, account changes).
"""


# ── Result Extraction Helper ───────────────────────────────────────────────────

_CATALOG_TOOL_NAMES = {
    "search_catalog_by_genre_and_artist",
    "search_catalog_by_title",
    "get_catalog_genres",
}


def _extract_catalog_results(messages: list, customer_id: str) -> dict:
    """Build last_results from any catalog tool outputs in the message list.

    Scans AIMessage.tool_calls to find which tool each ToolMessage came from,
    then collects results from catalog tools. Downstream agents can read this
    from state["last_results"] to understand what was just shown without re-querying.
    """
    call_id_to_name: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                call_id_to_name[tc["id"]] = tc["name"]

    catalog_data: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, ToolMessage):
            tool_name = call_id_to_name.get(msg.tool_call_id, "")
            if tool_name in _CATALOG_TOOL_NAMES:
                catalog_data[tool_name] = msg.content

    result = {"agent": "catalog", "customer_id": customer_id}
    if catalog_data:
        result["data"] = catalog_data
    return result


# ── Agent Node ─────────────────────────────────────────────────────────────────

def catalog_agent_node(state: BotState) -> dict:
    """LangGraph node: run the Catalog agent for one customer turn.

    Assembles the catalog search tools plus transfer tools and invokes the agent.
    No system prompt formatting needed — catalog search is not customer-scoped.

    Returns:
        - A Command if the agent called a transfer tool (LangGraph routes it
          directly to the target node; no conditional edge needed).
        - A dict with messages, last_results, and active_agent="catalog" when
          the agent replied directly.
    """
    customer_id = state.get("customer_id") or config.CUSTOMER_ID

    model = ChatAnthropic(model=config.MODEL_NAME)

    all_tools = (
        [search_catalog_by_genre_and_artist, search_catalog_by_title, get_catalog_genres]
        + CATALOG_TRANSFER_TOOLS
    )

    agent = create_agent(model, tools=all_tools, system_prompt=CATALOG_AGENT_SYSTEM_PROMPT, middleware=[MODEL_RETRY])

    trimmed = trim_messages(
        state["messages"],
        max_tokens=10,
        token_counter=len,
        strategy="last",
        include_system=False,
        start_on="human",
    )
    response = agent.invoke({"messages": trimmed})

    # A Command means a transfer tool was called: return as-is so LangGraph
    # routes directly to the target node in the same superstep.
    if isinstance(response, Command):
        return response

    messages = response.get("messages", [])
    last_results = _extract_catalog_results(messages, customer_id)

    return {
        "messages": messages,
        "last_results": last_results,
        "active_agent": "catalog",
    }
