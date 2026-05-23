"""
tests/test_catalog_agent.py — Unit tests for the Catalog agent.

All LLM calls are mocked via @patch("agents.catalog.create_agent") so these
tests run without a real API key or network access.

Run with: ANTHROPIC_API_KEY=test-dummy pytest tests/test_catalog_agent.py -v
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from unittest.mock import MagicMock, patch

import pytest
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from agents.catalog import (
    CATALOG_AGENT_SYSTEM_PROMPT,
    catalog_agent_node,
)
from state import get_initial_state


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_state(content: str, customer_id: str = "1") -> dict:
    """Return a fresh BotState with a single HumanMessage."""
    state = get_initial_state()
    state["messages"] = [HumanMessage(content=content)]
    state["customer_id"] = customer_id
    return state


def _make_agent_response_with_catalog_results() -> dict:
    """Build a mock agent response that includes a catalog tool result.

    Simulates the message sequence produced when create_agent calls
    search_catalog_by_genre_and_artist and receives a ToolMessage back.
    """
    ai_tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_catalog_by_genre_and_artist",
                "id": "tc-001",
                "args": {"artist": "AC/DC"},
            }
        ],
    )
    tool_result_msg = ToolMessage(
        content=(
            "Track                        Artist  Album                    Genre  Price\n"
            "---------------------------- ------- ------------------------ -----  -----\n"
            "For Those About To Rock      AC/DC   For Those About To Rock  Rock   0.99\n"
            "Back In Black                AC/DC   Back In Black            Rock   0.99"
        ),
        tool_call_id="tc-001",
    )
    final_reply_msg = AIMessage(
        content="Yes, we have AC/DC in our catalog! Here are some tracks: For Those About To Rock, Back In Black."
    )
    return {"messages": [ai_tool_call_msg, tool_result_msg, final_reply_msg]}


# ── Agent behaviour tests ──────────────────────────────────────────────────────


@patch("agents.catalog.create_agent")
def test_catalog_agent_finds_existing_item(mock_create_agent):
    """When searching for AC/DC, the response must mention AC/DC tracks."""
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = _make_agent_response_with_catalog_results()
    mock_create_agent.return_value = mock_agent

    state = _make_state("Do you have AC/DC?")
    result = catalog_agent_node(state)

    assert not isinstance(result, Command), "Expected a dict (direct reply), not a Command"

    messages = result.get("messages", [])
    all_content = " ".join(
        m.content for m in messages if isinstance(m, (AIMessage, ToolMessage))
        and getattr(m, "content", "")
    )
    assert "AC/DC" in all_content, (
        f"Response must reference AC/DC when found in catalog. Got: {all_content!r}"
    )


@patch("agents.catalog.create_agent")
def test_catalog_agent_handles_not_found(mock_create_agent):
    """When an item is not found, the response must acknowledge it and offer escalation."""
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        "messages": [
            AIMessage(
                content=(
                    "I searched our catalog but couldn't find 'Xyzzyband Quorblefunk'. "
                    "This item is not available in our store. Would you like me to "
                    "escalate this request so our team can look into sourcing it?"
                )
            )
        ]
    }
    mock_create_agent.return_value = mock_agent

    state = _make_state("Do you have Xyzzyband Quorblefunk?")
    result = catalog_agent_node(state)

    messages = result.get("messages", [])
    all_content = " ".join(
        m.content for m in messages if getattr(m, "content", "")
    ).lower()

    assert any(phrase in all_content for phrase in ("not found", "couldn't find", "not available", "don't have", "unavailable")), (
        f"Response must acknowledge item is not in catalog. Got: {all_content!r}"
    )
    assert any(phrase in all_content for phrase in ("escalat", "request", "support", "team", "look into")), (
        f"Response must offer escalation path when item is not found. Got: {all_content!r}"
    )


@patch("agents.catalog.create_agent")
def test_catalog_agent_offers_escalation_on_not_found(mock_create_agent):
    """transfer_to_escalation_agent must be in the catalog agent's tool list.

    This verifies the escalation trigger design: when a catalog search finds nothing,
    the agent has the transfer tool available to route directly to the Escalation
    agent without going back through the orchestrator.
    """
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        "messages": [AIMessage(content="That item is not in our catalog. Would you like to escalate?")]
    }
    mock_create_agent.return_value = mock_agent

    state = _make_state("Do you have Xyzzyband?")
    catalog_agent_node(state)

    mock_create_agent.assert_called_once()
    call_kwargs = mock_create_agent.call_args[1]
    tools = call_kwargs.get("tools", [])
    tool_names = {t.name for t in tools}

    assert "transfer_to_escalation_agent" in tool_names, (
        "transfer_to_escalation_agent must be in the catalog agent's tool list "
        f"so the agent can escalate when an item is not found. Tools found: {tool_names}"
    )


# ── Node function tests ────────────────────────────────────────────────────────


@patch("agents.catalog.create_agent")
def test_catalog_node_updates_active_agent(mock_create_agent):
    """catalog_agent_node must set active_agent to 'catalog' in the returned state."""
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        "messages": [AIMessage(content="Here are the catalog results.")]
    }
    mock_create_agent.return_value = mock_agent

    state = _make_state("What genres do you carry?")
    result = catalog_agent_node(state)

    assert not isinstance(result, Command), "Expected a dict (direct reply), not a Command"
    assert result.get("active_agent") == "catalog", (
        f"Expected active_agent='catalog', got {result.get('active_agent')!r}"
    )


@patch("agents.catalog.create_agent")
def test_catalog_node_updates_last_results(mock_create_agent):
    """When the agent calls a catalog search tool, last_results must be populated.

    The node inspects AIMessage.tool_calls and ToolMessage.tool_call_id pairs in
    the response to extract catalog data for cross-agent chaining.
    """
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = _make_agent_response_with_catalog_results()
    mock_create_agent.return_value = mock_agent

    state = _make_state("Do you have AC/DC?")
    result = catalog_agent_node(state)

    last_results = result.get("last_results", {})
    assert last_results.get("agent") == "catalog", (
        f"last_results['agent'] must be 'catalog', got {last_results.get('agent')!r}"
    )
    assert "data" in last_results, (
        "last_results must have a 'data' key when catalog search tools were called"
    )
    assert "search_catalog_by_genre_and_artist" in last_results["data"], (
        "last_results['data'] must contain the search_catalog_by_genre_and_artist result"
    )


@patch("agents.catalog.create_agent")
def test_catalog_node_passes_through_command_on_handoff(mock_create_agent):
    """When the agent calls a transfer tool, the Command must be returned unchanged."""
    transfer_msg = AIMessage(
        content="Let me escalate this for you.",
        tool_calls=[{"name": "transfer_to_escalation_agent", "id": "tc-x", "args": {}}],
    )
    transfer_command = Command(
        goto="escalation",
        update={
            "active_agent": "escalation",
            "unresolved_request": "Rare vinyl not in catalog",
            "messages": [transfer_msg],
        },
        graph=Command.PARENT,
    )
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = transfer_command
    mock_create_agent.return_value = mock_agent

    state = _make_state("Do you have that rare vinyl pressing?")
    result = catalog_agent_node(state)

    assert isinstance(result, Command), (
        "catalog_agent_node must return the Command unchanged when a transfer tool fires"
    )
    assert result.update.get("active_agent") == "escalation"


@patch("agents.catalog.create_agent")
def test_catalog_agent_tool_list_includes_all_catalog_tools(mock_create_agent):
    """All three catalog search tools must be bound to the agent."""
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {"messages": [AIMessage(content="Here are genres.")]}
    mock_create_agent.return_value = mock_agent

    state = _make_state("What genres do you carry?")
    catalog_agent_node(state)

    mock_create_agent.assert_called_once()
    call_kwargs = mock_create_agent.call_args[1]
    tools = call_kwargs.get("tools", [])
    tool_names = {t.name for t in tools}

    for expected in ("search_catalog_by_genre_and_artist", "search_catalog_by_title", "get_catalog_genres"):
        assert expected in tool_names, (
            f"Tool '{expected}' must be in the catalog agent's tool list. "
            f"Tools found: {tool_names}"
        )
