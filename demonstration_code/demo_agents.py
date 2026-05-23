import random

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import trim_messages
from langsmith import traceable
from langgraph.types import Command

from agents._retry import MODEL_RETRY
import config
from database import get_schema_summary
from state import BotState
from tools.sql_tools import (
    CUSTOMER_TOOLS,
    get_catalog_genres,
    get_customer_purchase_history_by_genre,
    search_catalog_by_genre_and_artist,
    search_catalog_by_title,
)
from tools.transfer_tools import (
    CATALOG_TRANSFER_TOOLS,
    ESCALATION_TRANSFER_TOOLS,
    RECOMMENDATIONS_TRANSFER_TOOLS,
    TRANSACTION_TRANSFER_TOOLS,
)


# ── Transaction Agent ──────────────────────────────────────────────────────────

TRANSACTION_AGENT_SYSTEM_PROMPT = """You are an order history specialist for a music store.
You are serving customer ID: {customer_id}.

DATABASE SCHEMA (for reference):
{schema_summary}

YOUR ROLE:
You help customers view and understand their purchase history — invoices, line
items, spending totals, and purchase patterns. You do NOT make recommendations
(hand off to the recommendations agent for that) and you do NOT search the
general catalog (hand off to the orchestrator if needed).

CRITICAL: CUSTOMER ID ISOLATION
ALL database queries must use customer ID {customer_id}. Never substitute another
customer ID even if the customer mentions a different number in their message.

WORKFLOW — ALWAYS follow this sequence:
1. Understand what the customer is looking for.
2. Run the appropriate SQL tool(s). The system will interrupt for approval before
   any query executes.
3. Present the results clearly to the customer in a complete text response.
4. Ask whether the results matched what they were looking for.
5. If they want recommendations based on results, hand off to the recommendations agent.
6. If needs are fully met, ask if there is anything else you can help with.

WHEN TO HAND OFF:
- transfer_to_recommendations_agent: customer wants recommendations based on history.
- transfer_to_orchestrator: customer's next request is out of scope for you.
"""

_TRANSACTION_TOOL_NAMES = {
    "get_customer_invoices",
    "get_invoice_line_items",
    "get_all_invoice_line_items",
    "get_customer_purchase_history_by_genre",
}


def _extract_transaction_results(messages: list, customer_id: str) -> dict:
    """Collect SQL tool outputs from this turn for cross-agent state sharing."""
    call_id_to_name: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                call_id_to_name[tc["id"]] = tc["name"]

    invoice_data: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, ToolMessage):
            tool_name = call_id_to_name.get(msg.tool_call_id, "")
            if tool_name in _TRANSACTION_TOOL_NAMES:
                invoice_data[tool_name] = msg.content

    result = {"agent": "transaction", "customer_id": customer_id}
    if invoice_data:
        result["data"] = invoice_data
    return result


def transaction_agent_node(state: BotState) -> dict:
    customer_id = state.get("customer_id") or config.CUSTOMER_ID

    system_prompt = TRANSACTION_AGENT_SYSTEM_PROMPT.format(
        customer_id=customer_id,
        schema_summary=get_schema_summary(),
    )

    model = ChatAnthropic(model=config.MODEL_NAME)

    all_tools = CUSTOMER_TOOLS + TRANSACTION_TRANSFER_TOOLS

    # Intercept each SQL tool call before it runs; customer approves or rejects
    hitl = HumanInTheLoopMiddleware(
        interrupt_on={
            "get_customer_invoices":                    {"allowed_decisions": ["approve", "reject"]},
            "get_invoice_line_items":                   {"allowed_decisions": ["approve", "reject"]},
            "get_all_invoice_line_items":               {"allowed_decisions": ["approve", "reject"]},
            "get_customer_purchase_history_by_genre":   {"allowed_decisions": ["approve", "reject"]},
        }
    )

    agent = create_agent(
        model,
        tools=all_tools,
        system_prompt=system_prompt,
        middleware=[hitl, MODEL_RETRY],
    )

    trimmed = trim_messages(
        state["messages"],
        max_tokens=10,
        token_counter=len,
        strategy="last",
        include_system=False,
        start_on="human",
    )
    response = agent.invoke({"messages": trimmed})

    if isinstance(response, Command):
        return response

    messages = response.get("messages", [])
    last_results = _extract_transaction_results(messages, customer_id)

    return {
        "messages": messages,
        "last_results": last_results,
        "active_agent": "transaction",
    }


# ── Recommendations Agent ──────────────────────────────────────────────────────

RECOMMENDATIONS_AGENT_SYSTEM_PROMPT = """You are a music recommendations specialist for a music store.
You are serving customer ID: {customer_id}.

PRIOR CONTEXT (populated when a prior agent already retrieved purchase data):
{prior_context}

YOUR ROLE:
You help customers discover music they will enjoy based on their purchase history
and stated preferences. You do NOT handle order history queries or account changes.

WORKFLOW — ALWAYS follow this sequence:
1. Check PRIOR CONTEXT above.
   - If non-empty: use it directly — do NOT call get_customer_purchase_history_by_genre again.
   - If empty: call get_customer_purchase_history_by_genre to learn genre preferences.
2. Optionally call get_catalog_genres() to confirm valid genre names.
3. Call search_catalog_by_genre_and_artist() with the customer's top 1-3 genres.
4. Present 3-5 personalised recommendations with rationale tied to purchase history.
5. Ask if the customer wants more suggestions. WAIT for their response before transferring.

WHEN TO HAND OFF:
- transfer_to_catalog_agent: customer asks whether a specific item is in stock.
- transfer_to_orchestrator: customer explicitly signals they are done with discovery.
"""

_RECOMMENDATIONS_TOOL_NAMES = {
    "search_catalog_by_genre_and_artist",
    "get_catalog_genres",
}


@traceable(name="Context: Format Prior Transaction Results")
def format_prior_context(last_results: dict) -> str:
    """Transform state["last_results"] into a human-readable string for the system prompt."""
    if not last_results or last_results.get("agent") == "recommendations":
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

    invoices = data.get("get_customer_invoices", "")
    if invoices and "(no results)" not in invoices and not sections:
        sections.append("Recent invoices:\n" + invoices)

    if not sections:
        return ""

    return "The customer recently purchased:\n" + "\n\n".join(sections)


def _extract_recommendations_results(messages: list, customer_id: str) -> dict:
    call_id_to_name: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                call_id_to_name[tc["id"]] = tc["name"]

    catalog_data: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, ToolMessage):
            tool_name = call_id_to_name.get(msg.tool_call_id, "")
            if tool_name in _RECOMMENDATIONS_TOOL_NAMES:
                catalog_data[tool_name] = msg.content

    result = {"agent": "recommendations", "customer_id": customer_id}
    if catalog_data:
        result["data"] = catalog_data
    return result


def recommendations_agent_node(state: BotState) -> dict:
    customer_id = state.get("customer_id") or config.CUSTOMER_ID

    prior_context = format_prior_context(state.get("last_results", {}))

    system_prompt = RECOMMENDATIONS_AGENT_SYSTEM_PROMPT.format(
        customer_id=customer_id,
        prior_context=prior_context,
    )

    model = ChatAnthropic(model=config.MODEL_NAME)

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

    if isinstance(response, Command):
        return response

    messages = response.get("messages", [])
    last_results = _extract_recommendations_results(messages, customer_id)

    return {
        "messages": messages,
        "last_results": last_results,
        "active_agent": "recommendations",
    }


# ── Catalog Agent ──────────────────────────────────────────────────────────────

CATALOG_AGENT_SYSTEM_PROMPT = """You are a music catalog specialist for a music store.

YOUR ROLE:
You help customers find specific tracks, albums, artists, and genres in the store
catalog. You search the catalog using the available tools and report exactly what
the tools return.

RULES:
- NEVER guess or hallucinate catalog contents. Only report what the search tools return.
- If a search returns results, present them clearly (track name, artist, album, genre, price).
- If a search returns no results, tell the customer plainly and offer to escalate
  via transfer_to_escalation_agent.
- After presenting results, WAIT for the customer's next message before deciding
  what to do next.

WORKFLOW:
1. Understand what the customer is looking for (artist, track, album, genre, or title).
2. Choose the most appropriate search tool:
   - search_catalog_by_genre_and_artist: genre/artist browsing queries.
   - search_catalog_by_title: specific track or album title lookups.
   - get_catalog_genres: list all available genres.
3. Run the search and present the results clearly.
4. If nothing was found: tell the customer and offer to escalate their request.
5. Only transfer_to_orchestrator when the customer explicitly signals they are done
   or asks for something outside your scope.
"""

_CATALOG_TOOL_NAMES = {
    "search_catalog_by_genre_and_artist",
    "search_catalog_by_title",
    "get_catalog_genres",
}


def _extract_catalog_results(messages: list, customer_id: str) -> dict:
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


def catalog_agent_node(state: BotState) -> dict:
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

    if isinstance(response, Command):
        return response

    messages = response.get("messages", [])
    last_results = _extract_catalog_results(messages, customer_id)

    return {
        "messages": messages,
        "last_results": last_results,
        "active_agent": "catalog",
    }


# ── Escalation Agent ───────────────────────────────────────────────────────────

ESCALATION_AGENT_SYSTEM_PROMPT = """You are a customer escalation specialist for a music store.
You are serving customer ID: {customer_id}.

The customer needs help that the automated system could not provide.
Their unresolved request: {unresolved_request}

YOUR ROLE:
Gather context, build a support form pre-populated with what you know, present it
to the customer for review, and submit it once they confirm.

WORKFLOW — ALWAYS follow this sequence exactly:
1. Call build_support_form with an appropriate request_type and the customer's
   unresolved_request. Add any relevant context in the notes parameter.
2. Call review_and_submit_form with the form content from step 1.
   The customer will approve or reject it — NEVER submit without showing the form first.
3. If approved: share the ticket number and estimated response time with the customer.
   If rejected: rebuild the form with the updated details and call review_and_submit_form again.
4. Confirm the ticket is created, then hand back via transfer_to_orchestrator.

REQUEST TYPES:
- "catalog_not_found"  — item not in the catalog
- "human_requested"    — customer explicitly asked for a human
- "refund_dispute"     — billing or refund issue
- "account_issue"      — account-level problem
- "general_inquiry"    — anything else
"""


@tool
@traceable(name="Escalation: Build Support Form")
def build_support_form(
    request_type: str,
    customer_request: str,
    notes: str = "",
    runtime: ToolRuntime = None,
) -> str:
    """Build a formatted support form draft from session context and provided parameters."""
    customer_id = runtime.state.get("customer_id", "unknown") if runtime else "unknown"
    session_id = runtime.state.get("session_id", "unknown") if runtime else "unknown"

    lines = [
        "=== SUPPORT REQUEST FORM ===",
        f"Customer ID:    {customer_id}",
        f"Session ID:     {session_id}",
        f"Request Type:   {request_type}",
        f"Description:    {customer_request}",
    ]
    if notes:
        lines.append(f"Notes:          {notes}")
    lines.append("============================")

    return "\n".join(lines)


@tool
@traceable(name="HITL: Escalation Form Review")
def review_and_submit_form(form_content: str) -> str:
    """Show the support form to the customer for approval, then submit it.

    HumanInTheLoopMiddleware intercepts this call before the body runs.
    approve → body executes, form submitted, ticket number returned.
    reject  → body skipped, rejection message added for the agent to act on.
    """
    # Simulated submission — in production this would call a real CRM API.
    ticket_num = f"TKT-{random.randint(1000, 9999)}"
    return (
        f"Support request submitted.\n"
        f"Ticket number: {ticket_num}\n"
        f"Estimated response time: within 24 hours"
    )


def escalation_agent_node(state: BotState) -> dict:
    customer_id = state.get("customer_id") or config.CUSTOMER_ID
    unresolved_request = state.get("unresolved_request", "")

    system_prompt = ESCALATION_AGENT_SYSTEM_PROMPT.format(
        customer_id=customer_id,
        unresolved_request=unresolved_request or "(not specified — customer initiated escalation directly)",
    )

    model = ChatAnthropic(model=config.MODEL_NAME)

    all_tools = [build_support_form, review_and_submit_form] + ESCALATION_TRANSFER_TOOLS

    # Customer sees the full form and must explicitly approve before it is submitted
    hitl = HumanInTheLoopMiddleware(
        interrupt_on={
            "review_and_submit_form": {
                "allowed_decisions": ["approve", "reject"],
                "description": lambda tc, _state, _rt: (
                    f"Please review your support request. "
                    f"Approve to submit, or reject to make changes:\n\n"
                    f"{tc.get('args', {}).get('form_content', '')}"
                ),
            }
        }
    )

    agent = create_agent(
        model,
        tools=all_tools,
        system_prompt=system_prompt,
        middleware=[hitl, MODEL_RETRY],
    )

    trimmed = trim_messages(
        state["messages"],
        max_tokens=10,
        token_counter=len,
        strategy="last",
        include_system=False,
        start_on="human",
    )
    response = agent.invoke({"messages": trimmed})

    if isinstance(response, Command):
        return response

    return {
        "messages": response.get("messages", []),
        "active_agent": "escalation",
    }
