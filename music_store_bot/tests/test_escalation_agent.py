"""
tests/test_escalation_agent.py — Unit tests for the Escalation agent.

All LLM calls are mocked via @patch("agents.escalation.create_agent") so these
tests run without a real API key or network access.

HITL tool tests call tool.func() directly (bypassing the LangChain tool wrapper)
with a mock ToolRuntime — the same pattern used in test_transfer_tools and
test_transaction_agent. interrupt() is patched at agents.escalation.interrupt so
it returns a fixed value instead of suspending the graph.

Run with: ANTHROPIC_API_KEY=test-dummy pytest tests/test_escalation_agent.py -v
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from unittest.mock import MagicMock, patch

import pytest
from langchain.messages import AIMessage, HumanMessage
from langgraph.types import Command

from agents.escalation import (
    ESCALATION_AGENT_SYSTEM_PROMPT,
    build_support_form,
    escalation_agent_node,
    review_and_submit_form,
)
from state import get_initial_state


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_state(content: str, customer_id: str = "1") -> dict:
    """Return a fresh BotState with a single HumanMessage."""
    state = get_initial_state()
    state["messages"] = [HumanMessage(content=content)]
    state["customer_id"] = customer_id
    return state


def _make_runtime(customer_id: str = "42", session_id: str = "sess-test") -> MagicMock:
    """Build a minimal mock ToolRuntime for tool tests."""
    runtime = MagicMock()
    runtime.state = {
        "customer_id": customer_id,
        "session_id": session_id,
        "messages": [HumanMessage(content="I need help")],
    }
    return runtime


# ── build_support_form tool tests ──────────────────────────────────────────────


def test_build_support_form_includes_customer_id():
    """The form output must contain the customer_id from runtime state."""
    runtime = _make_runtime(customer_id="42")
    result = build_support_form.func(
        request_type="catalog_not_found",
        customer_request="Limited edition vinyl record",
        runtime=runtime,
    )

    assert "42" in result, (
        f"Support form must contain customer_id '42' from runtime state. Got:\n{result}"
    )


def test_build_support_form_includes_request_description():
    """The form output must contain the customer_request text."""
    runtime = _make_runtime(customer_id="7")
    specific_request = "Limited edition Beatles White Album vinyl not in catalog"
    result = build_support_form.func(
        request_type="catalog_not_found",
        customer_request=specific_request,
        runtime=runtime,
    )

    assert specific_request in result, (
        f"Support form must contain the customer_request text. Got:\n{result}"
    )


def test_build_support_form_includes_request_type():
    """The form output must contain the request_type."""
    runtime = _make_runtime()
    result = build_support_form.func(
        request_type="human_requested",
        customer_request="I want to speak to a person",
        runtime=runtime,
    )

    assert "human_requested" in result, (
        f"Support form must contain the request_type. Got:\n{result}"
    )


def test_build_support_form_includes_notes_when_provided():
    """When notes are provided, they must appear in the form output."""
    runtime = _make_runtime()
    result = build_support_form.func(
        request_type="catalog_not_found",
        customer_request="Rare vinyl",
        notes="Agent searched by title and genre, both returned no results",
        runtime=runtime,
    )

    assert "Agent searched by title and genre" in result, (
        f"Support form must include notes when provided. Got:\n{result}"
    )


def test_build_support_form_includes_session_id():
    """The form output must contain the session_id from runtime state."""
    runtime = _make_runtime(session_id="sess-test-xyz")
    result = build_support_form.func(
        request_type="catalog_not_found",
        customer_request="Vinyl record",
        runtime=runtime,
    )

    assert "sess-test-xyz" in result, (
        f"Support form must contain session_id from runtime state. Got:\n{result}"
    )


# ── review_and_submit_form tool tests ─────────────────────────────────────────


def test_review_and_submit_returns_ticket_on_approval():
    """When approved (middleware runs the tool body), it returns a ticket number.

    With HumanInTheLoopMiddleware (approve type), the tool body runs only when
    the customer approves. The tool body always submits and returns a ticket.
    """
    result = review_and_submit_form.func(
        form_content=(
            "=== SUPPORT REQUEST FORM ===\n"
            "Customer ID:    42\n"
            "Request Type:   catalog_not_found\n"
            "Description:    Limited edition vinyl\n"
            "============================"
        )
    )

    assert "TKT-" in result, (
        f"Submission must return a ticket number (format TKT-XXXX). Got: {result!r}"
    )
    assert "within 24 hours" in result.lower(), (
        f"Response must include the response time estimate. Got: {result!r}"
    )


def test_review_and_submit_ticket_format():
    """Ticket number must be in TKT-NNNN format."""
    import re
    result = review_and_submit_form.func(form_content="=== SUPPORT REQUEST FORM ===\n====")
    assert re.search(r"TKT-\d{4}", result), (
        f"Ticket must match TKT-NNNN format. Got: {result!r}"
    )


# ── Escalation agent node tests ────────────────────────────────────────────────


def test_escalation_system_prompt_contains_template_placeholders():
    """The system prompt must have {customer_id} and {unresolved_request} placeholders."""
    assert "{customer_id}" in ESCALATION_AGENT_SYSTEM_PROMPT, (
        "ESCALATION_AGENT_SYSTEM_PROMPT must contain {customer_id} as a template variable"
    )
    assert "{unresolved_request}" in ESCALATION_AGENT_SYSTEM_PROMPT, (
        "ESCALATION_AGENT_SYSTEM_PROMPT must contain {unresolved_request} as a template variable"
    )
    formatted = ESCALATION_AGENT_SYSTEM_PROMPT.format(
        customer_id="99", unresolved_request="test request"
    )
    assert "99" in formatted
    assert "test request" in formatted


@patch("agents.escalation.create_agent")
def test_escalation_node_reads_unresolved_request_from_state(mock_create_agent):
    """The system prompt must include the unresolved_request value from state.

    This verifies that the Escalation agent sees the customer's original request
    (set by the calling agent via transfer_to_escalation_agent) so it can
    pre-populate the support form without asking the customer to repeat themselves.
    """
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        "messages": [AIMessage(content="I'll create a support ticket for you.")]
    }
    mock_create_agent.return_value = mock_agent

    state = _make_state("I need help")
    state["unresolved_request"] = "Limited edition vinyl pressing not in catalog"

    escalation_agent_node(state)

    mock_create_agent.assert_called_once()
    call_kwargs = mock_create_agent.call_args[1]
    system_prompt = call_kwargs.get("system_prompt", "")

    assert "Limited edition vinyl pressing not in catalog" in system_prompt, (
        "System prompt must contain the unresolved_request value from state so the agent "
        "can pre-populate the support form. "
        f"System prompt received:\n{system_prompt[:500]}"
    )


@patch("agents.escalation.create_agent")
def test_escalation_node_updates_active_agent(mock_create_agent):
    """escalation_agent_node must set active_agent to 'escalation'."""
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        "messages": [AIMessage(content="I've submitted your support ticket.")]
    }
    mock_create_agent.return_value = mock_agent

    state = _make_state("I need to speak with someone")
    state["unresolved_request"] = "Complex billing issue"

    result = escalation_agent_node(state)

    assert not isinstance(result, Command), "Expected a dict (direct reply), not a Command"
    assert result.get("active_agent") == "escalation", (
        f"Expected active_agent='escalation', got {result.get('active_agent')!r}"
    )


@patch("agents.escalation.create_agent")
def test_escalation_node_passes_through_command_on_handoff(mock_create_agent):
    """When the agent calls a transfer tool, the Command must be returned unchanged."""
    transfer_msg = AIMessage(
        content="Ticket submitted. Handing back to orchestrator.",
        tool_calls=[{"name": "transfer_to_orchestrator", "id": "tc-x", "args": {}}],
    )
    transfer_command = Command(
        goto="orchestrator",
        update={"active_agent": "orchestrator", "messages": [transfer_msg]},
        graph=Command.PARENT,
    )
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = transfer_command
    mock_create_agent.return_value = mock_agent

    state = _make_state("Please escalate my issue")
    state["unresolved_request"] = "Need a human"

    result = escalation_agent_node(state)

    assert isinstance(result, Command), (
        "escalation_agent_node must return the Command unchanged when a transfer tool fires"
    )
    assert result.update.get("active_agent") == "orchestrator"


@patch("agents.escalation.create_agent")
def test_escalation_node_injects_customer_id_in_system_prompt(mock_create_agent):
    """The system prompt must inject customer_id from state."""
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        "messages": [AIMessage(content="Ticket created.")]
    }
    mock_create_agent.return_value = mock_agent

    state = _make_state("Help me", customer_id="77")
    state["unresolved_request"] = "Some issue"

    escalation_agent_node(state)

    mock_create_agent.assert_called_once()
    call_kwargs = mock_create_agent.call_args[1]
    system_prompt = call_kwargs.get("system_prompt", "")

    assert "77" in system_prompt, (
        "System prompt must inject customer_id '77' from state. "
        f"System prompt:\n{system_prompt[:300]}"
    )


@patch("agents.escalation.create_agent")
def test_escalation_node_tool_list_includes_form_tools(mock_create_agent):
    """build_support_form and review_and_submit_form must be in the agent's tool list."""
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        "messages": [AIMessage(content="I'll help you escalate.")]
    }
    mock_create_agent.return_value = mock_agent

    state = _make_state("I need human help")
    state["unresolved_request"] = "Item not found"

    escalation_agent_node(state)

    mock_create_agent.assert_called_once()
    call_kwargs = mock_create_agent.call_args[1]
    tools = call_kwargs.get("tools", [])
    tool_names = {t.name for t in tools}

    assert "build_support_form" in tool_names, (
        f"build_support_form must be in escalation agent tool list. Found: {tool_names}"
    )
    assert "review_and_submit_form" in tool_names, (
        f"review_and_submit_form must be in escalation agent tool list. Found: {tool_names}"
    )
