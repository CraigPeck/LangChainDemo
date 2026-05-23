import uuid
from typing import Annotated

from langchain.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

import config


class BotState(TypedDict):
    """Shared state passed to every node and edge in the graph."""

    # Conversation history — add_messages appends rather than overwrites
    messages: Annotated[list[AnyMessage], add_messages]

    # Authenticated customer ID — set once at session start, never from user input
    customer_id: str

    # Currently active agent; read by conditional edges for routing
    # Valid values: "orchestrator" | "transaction" | "recommendations"
    #               | "catalog" | "escalation"
    active_agent: str

    # Most recent data payload — enables multi-hop chaining between agents
    last_results: dict

    # Unique session identifier used as LangGraph thread_id for checkpointing
    session_id: str

    # Unresolved customer request forwarded to the escalation agent
    unresolved_request: str

    # True when input guardrails reject the user's message
    flagged: bool

    # True when output guardrails intercept an unsafe agent response
    guardrail_fired: bool


def get_initial_state() -> BotState:
    """Return a fresh BotState with all default values populated."""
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
