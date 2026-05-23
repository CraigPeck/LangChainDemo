"""
agents/recommendations.py — Music Recommendations agent.

Layer: Specialist (Layer 3). This agent personalises music suggestions based on
the customer's purchase history and the store catalog.

Shared catalog tool design ("catalog as engine"):
search_catalog_by_genre_and_artist is the single catalog query implementation
shared between this agent and the Catalog agent. Here it powers the
recommendation engine: genres derived from the customer's purchase history are
passed in as parameters to find catalog music the customer has not yet bought.
In the Catalog agent, the same tool is exposed directly for customer-initiated
browsing queries. One implementation, two UX contexts, zero risk of divergence
— the same SQL and scoring logic applies in both places.

Prior context injection:
When the Transaction agent has already retrieved a customer's purchase history,
that data is stored in state["last_results"]. Rather than discarding it and
re-querying, this agent calls format_prior_context() to transform the raw dict
into a human-readable summary and injects it into the system prompt as
{prior_context}. The agent then sees the transaction data without an extra
database round-trip. This is the mechanism that makes multi-hop chaining
practical: the customer can say "recommend something similar to what I bought"
immediately after a transaction lookup and the redundant query is skipped.
LangSmith traces will show the purchase-history tool call absent when
prior_context is non-empty.
"""

from langchain.agents import create_agent
from agents._retry import MODEL_RETRY
from langchain.messages import AIMessage, ToolMessage
from langchain_core.messages import trim_messages
from langchain_anthropic import ChatAnthropic
from langsmith import traceable

import config
from state import BotState
from tools.sql_tools import (
    get_catalog_genres,
    get_customer_purchase_history_by_genre,
    search_catalog_by_genre_and_artist,
)
from tools.transfer_tools import RECOMMENDATIONS_TRANSFER_TOOLS


# ── System Prompt ──────────────────────────────────────────────────────────────

RECOMMENDATIONS_AGENT_SYSTEM_PROMPT = """You are a music recommendations specialist for a music store.
You are serving customer ID: {customer_id}.

PRIOR CONTEXT (populated when a prior agent already retrieved purchase data):
{prior_context}

YOUR ROLE:
You help customers discover music they will enjoy based on their purchase history
and stated preferences. You search the catalog for tracks and artists in genres
the customer already loves, then present personalised recommendations with rationale.
You do NOT handle order history queries (hand off to the orchestrator) and you do
NOT process purchases or account changes (hand off to the orchestrator).

WORKFLOW — ALWAYS follow this sequence:
1. Check the PRIOR CONTEXT section above.
   - If prior_context is non-empty: it already contains the customer's purchase
     history. Use it directly — do NOT call get_customer_purchase_history_by_genre
     again. Redundant queries add latency without adding information.
   - If prior_context is empty: call get_customer_purchase_history_by_genre with
     customer_id={customer_id} to understand the customer's genre preferences
     before searching the catalog.
2. Optionally call get_catalog_genres() to confirm which genre names are valid
   in the catalog before passing them to the search tool.
3. Call search_catalog_by_genre_and_artist() with the customer's top 1-3 genres
   to find tracks in the catalog they may not have purchased yet. You may run
   this tool multiple times with different genre parameters to broaden coverage.
4. Present 3-5 personalised recommendations. For each recommendation include:
   - Track name, artist, album, and genre
   - A brief rationale tied to the customer's purchase history, e.g.:
     "Since you've purchased a lot of Rock, you might enjoy..."
5. After presenting recommendations, ask if the customer would like more
   suggestions, different genres, or has anything else they want to explore.
   WAIT for the customer's response — do NOT immediately transfer to the
   orchestrator just because you've shown recommendations. The customer may
   want to refine suggestions, ask about different genres, or continue browsing.

WHEN TO HAND OFF:
- transfer_to_catalog_agent: customer asks whether a specific item is available,
  or wants to search the catalog by track/album name rather than by preference.
  Examples: "Do you have that in stock?", "Is Iron Maiden available?"
- transfer_to_orchestrator: ONLY when the customer explicitly signals they are
  done with music discovery, or asks for something outside your scope (order
  history, account help, etc.). Do NOT transfer just because you showed
  recommendations — stay in the conversation and handle follow-up questions.
"""


# ── Prior Context Helper ───────────────────────────────────────────────────────

@traceable(name="Context: Format Prior Transaction Results")
def format_prior_context(last_results: dict) -> str:
    """Transform state["last_results"] into human-readable agent context.

    Raw state data (a dict of invoice rows) is not directly useful as agent context.
    This function transforms it into a human-readable summary the LLM can reason about.
    This is context engineering — deciding not just WHAT information each agent sees,
    but HOW it is formatted for that agent's specific task.
    """
    # This is state sharing made visible in the agent's context. Without this
    # injection, the agent would re-query purchase history even when the
    # Transaction agent just retrieved it. LangSmith traces will show this
    # tool call being skipped when prior_context is non-empty.
    if not last_results:
        return ""

    # Our own previous results carry no transaction context worth re-injecting.
    if last_results.get("agent") == "recommendations":
        return ""

    data = last_results.get("data", {})
    if not data:
        return ""

    sections = []

    genre_history = data.get("get_customer_purchase_history_by_genre", "")
    if genre_history and "(no results)" not in genre_history:
        sections.append("Genre purchase history:\n" + genre_history)

    line_items = data.get("get_invoice_line_items", "")
    if line_items and "(no results)" not in line_items:
        sections.append("Recent purchase line items:\n" + line_items)

    # Include invoice summary only when no richer data is available.
    invoices = data.get("get_customer_invoices", "")
    if invoices and "(no results)" not in invoices and not sections:
        sections.append("Recent invoices:\n" + invoices)

    if not sections:
        return ""

    return "The customer recently purchased:\n" + "\n\n".join(sections)


# ── Catalog Result Extraction ──────────────────────────────────────────────────

_CATALOG_TOOL_NAMES = {
    "search_catalog_by_genre_and_artist",
    "get_catalog_genres",
}


def _extract_catalog_results(messages: list, customer_id: str) -> dict:
    """Build last_results from any catalog tool outputs in the message list.

    Mirrors _extract_last_results in transaction.py but scoped to catalog tools.
    Downstream agents (e.g., Catalog) can read this dict from state["last_results"]
    to understand what recommendations were just shown without re-querying.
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

    result = {"agent": "recommendations", "customer_id": customer_id}
    if catalog_data:
        result["data"] = catalog_data
    return result


# ── Agent Node ─────────────────────────────────────────────────────────────────

def recommendations_agent_node(state: BotState) -> dict:
    """LangGraph node: run the Recommendations agent for one customer turn.

    Reads state["last_results"] to build prior_context (skipping a redundant
    purchase-history query when the Transaction agent already fetched it), then
    formats the system prompt and invokes the agent with the full tool set.

    Returns:
        - A Command if the agent called a transfer tool (LangGraph routes it
          directly to the target node; no conditional edge needed).
        - A dict with messages, last_results, and active_agent="recommendations"
          when the agent replied directly.
    """
    customer_id = state.get("customer_id") or config.CUSTOMER_ID

    prior_context = format_prior_context(state.get("last_results", {}))

    system_prompt = RECOMMENDATIONS_AGENT_SYSTEM_PROMPT.format(
        customer_id=customer_id,
        prior_context=prior_context,
    )

    model = ChatAnthropic(model=config.MODEL_NAME)

    # search_catalog_by_genre_and_artist is the shared catalog tool — the same
    # implementation used by the Catalog agent. In LangSmith traces, you will see
    # this tool called with genre/artist parameters derived from the customer's
    # purchase history. The Recommendations agent uses it as an engine; the Catalog
    # agent exposes it directly. Single tool, two UX contexts.
    all_tools = (
        [get_customer_purchase_history_by_genre, search_catalog_by_genre_and_artist, get_catalog_genres]
        + RECOMMENDATIONS_TRANSFER_TOOLS
    )

    agent = create_agent(model, tools=all_tools, system_prompt=system_prompt, middleware=[MODEL_RETRY])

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
    from langgraph.types import Command
    if isinstance(response, Command):
        return response

    messages = response.get("messages", [])
    last_results = _extract_catalog_results(messages, customer_id)

    return {
        "messages": messages,
        "last_results": last_results,
        "active_agent": "recommendations",
    }
