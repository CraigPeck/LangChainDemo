"""
tests/test_orchestrator.py — Unit tests for the orchestrator node.

All LLM calls are mocked via @patch("nodes.orchestrator.create_agent") so
these tests run without a real API key or network access.

Each test sets up a mock agent whose invoke() returns a pre-determined Command
(simulating a transfer tool call) or a dict (simulating a direct reply). This
verifies that orchestrator_node correctly:
  - Passes messages to the agent
  - Returns transfer Commands unchanged (preserving LangGraph routing)
  - Sets active_agent="orchestrator" when no transfer tool is called
  - Instantiates create_agent with ONLY the routing transfer tools

Run with: ANTHROPIC_API_KEY=test-dummy pytest tests/test_orchestrator.py -v
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from unittest.mock import MagicMock, patch

import pytest
from langchain.messages import AIMessage, HumanMessage
from langgraph.graph import END
from langgraph.types import Command

from nodes.orchestrator import (
    ORCHESTRATOR_SYSTEM_PROMPT,
    orchestrator_node,
    route_from_orchestrator,
)
from state import get_initial_state
from tools.transfer_tools import ORCHESTRATOR_TRANSFER_TOOLS


def _make_state(content: str) -> dict:
    """Return a fresh BotState with a single HumanMessage."""
    state = get_initial_state()
    state["messages"] = [HumanMessage(content=content)]
    return state


def _make_transfer_command(target: str) -> Command:
    """Return a Command mimicking what a transfer tool would produce."""
    transfer_msg = AIMessage(
        content=f"Transferring to {target}",
        tool_calls=[{"name": f"transfer_to_{target}_agent", "id": "call-1", "args": {}}],
    )
    return Command(
        goto=target,
        update={
            "active_agent": target,
            "messages": [transfer_msg],
        },
        graph=Command.PARENT,
    )


# ── Routing intent tests ───────────────────────────────────────────────────────


@patch("nodes.orchestrator.create_agent")
def test_transaction_intent_routes_to_transaction(mock_create_agent):
    """A message about past purchases should route active_agent to 'transaction'."""
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = _make_transfer_command("transaction")
    mock_create_agent.return_value = mock_agent

    state = _make_state("What did I buy last month?")
    result = orchestrator_node(state)

    assert isinstance(result, Command), (
        "orchestrator_node must return the Command from the transfer tool"
    )
    assert result.update["active_agent"] == "transaction", (
        f"Expected active_agent='transaction', got {result.update.get('active_agent')!r}"
    )


@patch("nodes.orchestrator.create_agent")
def test_recommendation_intent_routes_to_recommendations(mock_create_agent):
    """A message asking for music suggestions should route to 'recommendations'."""
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = _make_transfer_command("recommendations")
    mock_create_agent.return_value = mock_agent

    state = _make_state("What music would I like?")
    result = orchestrator_node(state)

    assert isinstance(result, Command)
    assert result.update["active_agent"] == "recommendations", (
        f"Expected active_agent='recommendations', got {result.update.get('active_agent')!r}"
    )


@patch("nodes.orchestrator.create_agent")
def test_catalog_intent_routes_to_catalog(mock_create_agent):
    """A message searching the store catalog should route to 'catalog'."""
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = _make_transfer_command("catalog")
    mock_create_agent.return_value = mock_agent

    state = _make_state("Do you have AC/DC albums?")
    result = orchestrator_node(state)

    assert isinstance(result, Command)
    assert result.update["active_agent"] == "catalog", (
        f"Expected active_agent='catalog', got {result.update.get('active_agent')!r}"
    )


@patch("nodes.orchestrator.create_agent")
def test_escalation_intent_routes_to_escalation(mock_create_agent):
    """A message requesting a human agent should route to 'escalation'."""
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = _make_transfer_command("escalation")
    mock_create_agent.return_value = mock_agent

    state = _make_state("I need to talk to a human")
    result = orchestrator_node(state)

    assert isinstance(result, Command)
    assert result.update["active_agent"] == "escalation", (
        f"Expected active_agent='escalation', got {result.update.get('active_agent')!r}"
    )


# ── Clarifying question behaviour ─────────────────────────────────────────────


@patch("nodes.orchestrator.create_agent")
def test_ambiguous_intent_asks_clarifying_question(mock_create_agent):
    """An ambiguous message must either ask a clarifying question or route — not error.

    When the agent asks a question (no transfer tool called), orchestrator_node
    returns a dict with active_agent='orchestrator'. When it routes directly,
    it returns a Command. Both outcomes are valid; the response must be
    appropriate for either path.
    """
    clarifying_reply = AIMessage(
        content="I'd be happy to help! Are you looking for order history, "
                "music recommendations, or something in our catalog?"
    )
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {"messages": [clarifying_reply]}
    mock_create_agent.return_value = mock_agent

    state = _make_state("I need help")
    result = orchestrator_node(state)

    if isinstance(result, Command):
        # Routed directly — acceptable
        assert result.update.get("active_agent") in {
            "transaction", "recommendations", "catalog", "escalation"
        }, f"Unexpected routing target: {result.update.get('active_agent')!r}"
    else:
        # Asked a clarifying question — active_agent must stay 'orchestrator'
        assert result.get("active_agent") == "orchestrator", (
            "When asking a clarifying question, active_agent must be 'orchestrator'"
        )
        assert result.get("messages"), "Clarifying response must include at least one message"


# ── Architectural constraint: no direct DB answers ────────────────────────────


@patch("nodes.orchestrator.create_agent")
def test_orchestrator_never_answers_database_questions_directly(mock_create_agent):
    """The orchestrator must route database questions rather than answering them.

    Verifies two constraints:
      1. create_agent is called with ONLY the four transfer tools — no SQL tools.
         This is the structural guarantee that the orchestrator cannot answer
         database questions even if the LLM wanted to.
      2. The node returns a Command (routing occurred), not invoice count data.
    """
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = _make_transfer_command("transaction")
    mock_create_agent.return_value = mock_agent

    state = _make_state("How many invoices do I have?")
    result = orchestrator_node(state)

    # Structural check: verify create_agent received only transfer tools
    mock_create_agent.assert_called_once()
    call_kwargs = mock_create_agent.call_args[1]
    tools_passed = call_kwargs.get("tools", [])
    passed_names = {t.name for t in tools_passed}
    expected_names = {t.name for t in ORCHESTRATOR_TRANSFER_TOOLS}

    assert passed_names == expected_names, (
        f"Orchestrator must be created with only transfer tools.\n"
        f"  Expected: {expected_names}\n"
        f"  Got:      {passed_names}"
    )

    # Behavioural check: result must be a routing Command, not raw DB data
    assert isinstance(result, Command), (
        "Orchestrator must route rather than answer database questions directly"
    )
    for msg in result.update.get("messages", []):
        content = str(getattr(msg, "content", "")).lower()
        assert not any(
            phrase in content
            for phrase in ("you have", "total invoices", "invoice count", "found 0", "found 1")
        ), f"Orchestrator must not return invoice count data. Got: {content!r}"


# ── route_from_orchestrator ───────────────────────────────────────────────────


def test_route_from_orchestrator_transaction():
    state = get_initial_state()
    state["active_agent"] = "transaction"
    assert route_from_orchestrator(state) == "transaction_agent"


def test_route_from_orchestrator_recommendations():
    state = get_initial_state()
    state["active_agent"] = "recommendations"
    assert route_from_orchestrator(state) == "recommendations_agent"


def test_route_from_orchestrator_catalog():
    state = get_initial_state()
    state["active_agent"] = "catalog"
    assert route_from_orchestrator(state) == "catalog_agent"


def test_route_from_orchestrator_escalation():
    state = get_initial_state()
    state["active_agent"] = "escalation"
    assert route_from_orchestrator(state) == "escalation_agent"


def test_route_from_orchestrator_falls_through_to_end_when_still_orchestrator():
    """When active_agent is 'orchestrator', the clarifying-question path ends the turn."""
    state = get_initial_state()
    state["active_agent"] = "orchestrator"
    assert route_from_orchestrator(state) == END


def test_orchestrator_system_prompt_contains_customer_id_placeholder():
    """The system prompt must accept a customer_id template variable without raising."""
    formatted = ORCHESTRATOR_SYSTEM_PROMPT.format(customer_id="42")
    assert "42" in formatted, "customer_id must be injected into the formatted prompt"
