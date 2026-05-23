"""
state.py — LangGraph state schema for the Music Store Bot.

Layer: Foundation (Layer 0). BotState is the single source of truth for the
entire session. Every LangGraph node receives the current BotState as input and
returns a partial update dict; LangGraph merges the update into the shared state
before passing it to the next node.

Why TypedDict over dataclass or Pydantic?
  TypedDict gives LangGraph a lightweight, JSON-serialisable schema with no
  runtime overhead. Pydantic adds validation that is useful at system boundaries
  (e.g., HTTP request parsing) but adds latency inside the hot path of each
  node invocation. For internal state, TypedDict is the idiomatic LangGraph
  choice (per official docs).

Why add_messages instead of a plain list?
  A plain list would be OVERWRITTEN by each node's state update (the default
  LangGraph reducer for non-annotated fields). add_messages is a prebuilt
  reducer that APPENDS new messages and also handles in-place updates for
  existing messages (matched by message ID). This preserves the full
  conversation history across all agent handoffs without any node needing to
  explicitly read and re-return the existing list.

  Source: https://docs.langchain.com/oss/python/langgraph/graph-api
    "For brand new messages, it will simply append to existing list, but it
     will also handle the updates for existing messages correctly."
"""

import uuid
from typing import Annotated

from langchain.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

import config


class BotState(TypedDict):
    """Shared state object passed to every node and edge in the graph.

    Fields are grouped by concern: conversation history, identity/isolation,
    routing, result passing, and guardrails.
    """

    # ── Conversation History ──────────────────────────────────────────────────

    # Full multi-turn conversation history.
    # Annotated with add_messages so updates from nodes are APPENDED rather than
    # overwriting the list. This is the mechanism that lets a customer move from
    # "look up my last order" → "recommend something similar" without losing
    # prior context.
    messages: Annotated[list[AnyMessage], add_messages]

    # ── Identity & Data Isolation ─────────────────────────────────────────────

    # The authenticated customer's ID.
    # SECURITY — Three-layer isolation approach:
    #   Layer 1: Value is read from the ENVIRONMENT (config.CUSTOMER_ID) and
    #            injected once at session start by get_initial_state(). It is
    #            NEVER parsed from user input, never set by any agent, and
    #            never changed mid-session.
    #   Layer 2: Stored here in BotState so all nodes have read access without
    #            relying on a global or re-reading the env.
    #   Layer 3: Every SQL query tool in tools/sql_tools.py is parameterised
    #            by this value (e.g., WHERE CustomerId = ?) — never via
    #            f-string interpolation — preventing both data leakage and
    #            SQL injection.
    customer_id: str

    # ── Routing & Observability ───────────────────────────────────────────────

    # The agent that currently owns the conversation turn.
    # Read by conditional edges to decide which node to invoke next, and by
    # LangSmith to annotate traces with a human-readable agent label.
    # Valid values: "orchestrator" | "transaction" | "recommendations"
    #               | "catalog" | "escalation"
    active_agent: str

    # ── Cross-agent Result Passing ────────────────────────────────────────────

    # The most recently retrieved data payload from any agent.
    # This is the mechanism for multi-hop chaining: the Recommendations agent
    # reads the Transaction agent's results from this field rather than
    # re-querying the database, enabling context like
    # "recommend something similar to what I bought last time."
    # Defaults to {} — nodes check for keys rather than None to avoid KeyErrors.
    last_results: dict

    # ── Session Identity ──────────────────────────────────────────────────────

    # A unique identifier for this chat session.
    # Used as the LangGraph thread_id when invoking the graph with a checkpointer:
    #   config = {"configurable": {"thread_id": state["session_id"]}}
    # Also ties all LangSmith spans for the session together under one trace.
    session_id: str

    # ── Escalation Support ────────────────────────────────────────────────────

    # The customer request that the bot was unable to fulfil.
    # Set by transfer_to_escalation_agent so the Escalation agent can
    # auto-populate the support form without asking the customer to repeat
    # themselves. Defaults to "" — agents check for a non-empty string.
    unresolved_request: str

    # ── Guardrail Flags ───────────────────────────────────────────────────────

    # Set to True by guardrails_input when the user's message is rejected.
    # Conditional edges read this flag to route to a refusal response instead
    # of the orchestrator, short-circuiting the rest of the graph.
    flagged: bool

    # Set to True by guardrails_output when the agent's response fails a check.
    # Allows the graph to intercept and replace unsafe output before delivery.
    guardrail_fired: bool


def get_initial_state() -> BotState:
    """Return a fresh BotState with all default values populated.

    Called once per session at application startup. The session_id is generated
    here and used as the LangGraph thread_id for checkpointing — all state
    snapshots for this conversation are stored under this key in SQLite.

    customer_id is read from config (which reads from the environment) rather
    than being passed in, enforcing the rule that it is never derived from
    user-controlled data.
    """
    return BotState(
        messages=[],
        customer_id=config.CUSTOMER_ID,
        active_agent="orchestrator",
        last_results={},
        session_id=str(uuid.uuid4()),
        unresolved_request="",
        flagged=False,
        guardrail_fired=False,
    )
