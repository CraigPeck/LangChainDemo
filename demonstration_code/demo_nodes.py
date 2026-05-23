from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import trim_messages
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

import config
from agents.catalog import catalog_agent_node
from agents.escalation import escalation_agent_node
from agents.recommendations import recommendations_agent_node
from agents.transaction import transaction_agent_node
from nodes.guardrails_input import input_guardrails_node, reject_node
from nodes.guardrails_output import output_guardrails_node
from state import BotState


# ── Example node definition ────────────────────────────────────────────────────
#
# Every node is a plain function: receives BotState, returns a partial update
# dict (or a Command for agent handoffs). LangGraph merges the dict into shared
# state before calling the next node.

ORCHESTRATOR_SYSTEM_PROMPT = """You are a customer support assistant for a music store.
Your ONLY job is to understand what the customer needs and route them to the
right specialist using one of your four transfer tools:
  - transfer_to_transaction_agent      (order history, invoices)
  - transfer_to_recommendations_agent  (music suggestions)
  - transfer_to_catalog_agent          (catalog search)
  - transfer_to_escalation_agent       (human handoff)
"""


def orchestrator_node(state: BotState) -> dict:
    system_prompt = ORCHESTRATOR_SYSTEM_PROMPT.format(
        customer_id=state.get("customer_id") or config.CUSTOMER_ID
    )

    model = ChatAnthropic(model=config.MODEL_NAME)

    # create_agent binds the model to its tools and manages the tool-call loop
    agent = create_agent(
        model,
        tools=ORCHESTRATOR_TRANSFER_TOOLS,
        system_prompt=system_prompt,
    )

    # Trim history to keep token usage bounded across long sessions
    trimmed = trim_messages(
        state["messages"],
        max_tokens=20,
        token_counter=len,
        strategy="last",
        include_system=False,
        start_on="human",
    )
    response = agent.invoke({"messages": trimmed})

    # A Command means a transfer tool fired — LangGraph routes to the target node
    if isinstance(response, Command):
        return response

    # A dict means the agent replied directly (e.g. a clarifying question)
    return {"messages": response.get("messages", []), "active_agent": "orchestrator"}


def route_from_orchestrator(state: BotState) -> str:
    """Conditional edge function — only called when orchestrator returns a dict."""
    active = state.get("active_agent", "orchestrator")
    routing_map = {
        "transaction": "transaction_agent",
        "recommendations": "recommendations_agent",
        "catalog": "catalog_agent",
        "escalation": "escalation_agent",
    }
    return routing_map.get(active, END)


# ── Graph assembly ─────────────────────────────────────────────────────────────

def build_graph(checkpointer=None):
    builder = StateGraph(BotState)

    # Register nodes
    builder.add_node("input_guardrails", input_guardrails_node)
    builder.add_node("reject_node",       reject_node)
    builder.add_node("orchestrator",      orchestrator_node)
    builder.add_node("transaction",       transaction_agent_node)
    builder.add_node("recommendations",   recommendations_agent_node)
    builder.add_node("catalog",           catalog_agent_node)
    builder.add_node("escalation",        escalation_agent_node)
    builder.add_node("output_guardrails", output_guardrails_node)

    # Entry point — every message passes through input guardrails first
    builder.set_entry_point("input_guardrails")

    # Static edges
    builder.add_edge("reject_node", END)

    # Conditional edge — routes after orchestrator when it returns a plain dict
    builder.add_conditional_edges(
        "orchestrator",
        route_from_orchestrator,
        {
            "transaction_agent":     "transaction",
            "recommendations_agent": "recommendations",
            "catalog_agent":         "catalog",
            "escalation_agent":      "escalation",
            END:                     END,
        },
    )

    # All specialist agents feed into output guardrails before the graph ends
    for agent_node in ("transaction", "recommendations", "catalog", "escalation"):
        builder.add_edge(agent_node, "output_guardrails")

    return builder.compile(checkpointer=checkpointer)


# Compile once at import time (no checkpointer — LangSmith Studio injects its own)
app = build_graph()
