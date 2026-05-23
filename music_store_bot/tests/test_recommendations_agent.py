"""
tests/test_recommendations_agent.py — Unit tests for the Recommendations agent.

All LLM calls are mocked via @patch("agents.recommendations.create_agent") so
these tests run without a real API key or network access.

Run with: ANTHROPIC_API_KEY=test-dummy pytest tests/test_recommendations_agent.py -v
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from unittest.mock import MagicMock, patch

import pytest
from langchain.messages import AIMessage, HumanMessage
from langgraph.types import Command

from agents.recommendations import (
    RECOMMENDATIONS_AGENT_SYSTEM_PROMPT,
    format_prior_context,
    recommendations_agent_node,
)
from state import get_initial_state


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_state(content: str, customer_id: str = "1") -> dict:
    """Return a fresh BotState with a single HumanMessage."""
    state = get_initial_state()
    state["messages"] = [HumanMessage(content=content)]
    state["customer_id"] = customer_id
    return state


_MOCK_GENRE_TABLE = (
    "Genre      Tracks Purchased\n"
    "---------  ----------------\n"
    "Rock       15\n"
    "Jazz       8\n"
    "Metal      3"
)

_MOCK_LINE_ITEMS_TABLE = (
    "Track                        Artist         Album               Genre  Price  Qty\n"
    "---------------------------  -------------  ------------------  -----  -----  ---\n"
    "For Those About To Rock      AC/DC          For Those About To  Rock   0.99   1\n"
    "Back In Black                AC/DC          Back In Black       Rock   0.99   1"
)

_MOCK_LAST_RESULTS_WITH_DATA = {
    "agent": "transaction",
    "customer_id": "1",
    "data": {
        "get_customer_purchase_history_by_genre": _MOCK_GENRE_TABLE,
    },
}

_MOCK_LAST_RESULTS_WITH_LINE_ITEMS = {
    "agent": "transaction",
    "customer_id": "1",
    "data": {
        "get_customer_purchase_history_by_genre": _MOCK_GENRE_TABLE,
        "get_invoice_line_items": _MOCK_LINE_ITEMS_TABLE,
    },
}


# ── format_prior_context tests ─────────────────────────────────────────────────


def test_format_prior_context_returns_empty_for_empty_results():
    """format_prior_context({}) must return an empty string."""
    result = format_prior_context({})
    assert result == "", (
        f"Expected empty string for empty last_results, got {result!r}"
    )


def test_format_prior_context_returns_summary_for_invoice_data():
    """format_prior_context must return a non-empty string containing genre/artist
    information when last_results contains purchase history data."""
    result = format_prior_context(_MOCK_LAST_RESULTS_WITH_DATA)

    assert result != "", (
        "Expected a non-empty summary when last_results contains invoice data"
    )
    # The output must contain recognisable information from the source data.
    assert any(token in result for token in ("Rock", "Jazz", "Metal", "Genre")), (
        f"Summary must reference genre or artist information from last_results. Got: {result!r}"
    )


def test_format_prior_context_includes_line_items_when_present():
    """When last_results contains line item data, the summary must reference it."""
    result = format_prior_context(_MOCK_LAST_RESULTS_WITH_LINE_ITEMS)

    assert result != "", "Expected non-empty summary"
    # Must contain content from at least one of the data sections.
    has_genre_info = any(g in result for g in ("Rock", "Jazz", "Metal"))
    has_artist_info = "AC/DC" in result
    assert has_genre_info or has_artist_info, (
        f"Summary must reference genres or artists from last_results. Got: {result!r}"
    )


def test_format_prior_context_returns_empty_for_recommendations_agent_results():
    """When last_results comes from the recommendations agent itself, return empty
    to avoid injecting stale self-generated context into a new turn."""
    own_results = {
        "agent": "recommendations",
        "customer_id": "1",
        "data": {"search_catalog_by_genre_and_artist": "some catalog data"},
    }
    result = format_prior_context(own_results)
    assert result == "", (
        "Must return empty string when last_results.agent == 'recommendations'"
    )


# ── Node function tests ────────────────────────────────────────────────────────


@patch("agents.recommendations.create_agent")
def test_recommendations_node_updates_active_agent(mock_create_agent):
    """recommendations_agent_node must set active_agent to 'recommendations'."""
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        "messages": [AIMessage(content="Here are some recommendations for you.")]
    }
    mock_create_agent.return_value = mock_agent

    state = _make_state("What music should I listen to?")
    result = recommendations_agent_node(state)

    assert not isinstance(result, Command), (
        "Expected a dict (direct reply), not a Command"
    )
    assert result.get("active_agent") == "recommendations", (
        f"Expected active_agent='recommendations', got {result.get('active_agent')!r}"
    )


@patch("agents.recommendations.create_agent")
def test_recommendations_uses_shared_catalog_tool(mock_create_agent):
    """search_catalog_by_genre_and_artist must be in the agent's tool list.

    This verifies the shared-tool design: the same catalog query implementation
    used by the Catalog agent is also present here, serving as the recommendation
    engine rather than a direct customer search capability.
    """
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        "messages": [AIMessage(content="Recommendations based on your Rock purchases.")]
    }
    mock_create_agent.return_value = mock_agent

    state = _make_state("Recommend something for me")
    recommendations_agent_node(state)

    mock_create_agent.assert_called_once()
    call_kwargs = mock_create_agent.call_args[1]
    tools = call_kwargs.get("tools", [])
    tool_names = {t.name for t in tools}

    assert "search_catalog_by_genre_and_artist" in tool_names, (
        "search_catalog_by_genre_and_artist (the shared catalog tool) must be "
        f"in the agent's tool list. Tools found: {tool_names}"
    )


@patch("agents.recommendations.create_agent")
def test_recommendations_reads_last_results_when_available(mock_create_agent):
    """When last_results contains purchase data, the system prompt must include
    the formatted prior context so the agent skips the purchase-history query.

    This is state sharing made visible in the agent's context window.
    """
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        "messages": [AIMessage(content="Based on your Rock history, here are recommendations.")]
    }
    mock_create_agent.return_value = mock_agent

    state = _make_state("Give me recommendations")
    state["last_results"] = _MOCK_LAST_RESULTS_WITH_DATA

    recommendations_agent_node(state)

    mock_create_agent.assert_called_once()
    call_kwargs = mock_create_agent.call_args[1]
    system_prompt = call_kwargs.get("system_prompt", "")

    assert "Rock" in system_prompt, (
        "System prompt must contain the prior context (genre data) from last_results "
        "so the agent does not re-query the database. "
        f"System prompt received:\n{system_prompt[:500]}"
    )


@patch("agents.recommendations.create_agent")
def test_recommendations_queries_purchase_history_when_no_prior_context(mock_create_agent):
    """When last_results is empty, the system prompt must NOT contain injected
    purchase data, and get_customer_purchase_history_by_genre must be in the
    tool list so the agent can query it directly.
    """
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        "messages": [AIMessage(content="Let me look up your purchase history first.")]
    }
    mock_create_agent.return_value = mock_agent

    state = _make_state("Give me recommendations")
    state["last_results"] = {}  # no prior context from any agent

    recommendations_agent_node(state)

    mock_create_agent.assert_called_once()
    call_kwargs = mock_create_agent.call_args[1]
    system_prompt = call_kwargs.get("system_prompt", "")

    # No prior purchase data should be in the prompt.
    assert "recently purchased" not in system_prompt.lower() or (
        # The phrase appears in instructions, not as injected data.
        # Verify the genre table is absent (it would only appear if prior_context was set).
        "Genre      Tracks" not in system_prompt
        and "Rock       " not in system_prompt
    ), (
        "System prompt must not contain injected purchase data when last_results is empty"
    )

    # The tool must be available so the agent can call it.
    tools = call_kwargs.get("tools", [])
    tool_names = {t.name for t in tools}
    assert "get_customer_purchase_history_by_genre" in tool_names, (
        "get_customer_purchase_history_by_genre must be in the tool list when "
        f"there is no prior context. Tools found: {tool_names}"
    )


@patch("agents.recommendations.create_agent")
def test_recommendations_node_passes_through_command_on_handoff(mock_create_agent):
    """When the agent calls a transfer tool, the Command must be returned unchanged."""
    transfer_msg = AIMessage(
        content="Let me connect you with the catalog agent.",
        tool_calls=[{"name": "transfer_to_catalog_agent", "id": "tc-x", "args": {}}],
    )
    transfer_command = Command(
        goto="catalog",
        update={"active_agent": "catalog", "messages": [transfer_msg]},
        graph=Command.PARENT,
    )
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = transfer_command
    mock_create_agent.return_value = mock_agent

    state = _make_state("Do you have any Miles Davis albums in stock?")
    result = recommendations_agent_node(state)

    assert isinstance(result, Command), (
        "recommendations_agent_node must return the Command unchanged when a transfer tool fires"
    )
    assert result.update.get("active_agent") == "catalog"
