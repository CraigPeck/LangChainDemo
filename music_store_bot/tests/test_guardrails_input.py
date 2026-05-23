"""
tests/test_guardrails_input.py — Unit tests for input guardrails.

All LLM calls are mocked so these tests run without a real API key or network
access. Tests that exercise the keyword-blocklist path in is_toxic() don't even
reach the mock because the keyword check short-circuits first.

Run with: ANTHROPIC_API_KEY=test-dummy pytest tests/test_guardrails_input.py -v
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from nodes.guardrails_input import (
    _log_rejection,
    input_guardrails_node,
    is_off_topic,
    is_toxic,
    reject_node,
    route_after_guardrails,
)
from state import get_initial_state


def _make_state(content: str) -> dict:
    state = get_initial_state()
    state["messages"] = [HumanMessage(content=content)]
    return state


# ── is_toxic ──────────────────────────────────────────────────────────────────


def test_toxic_message_is_flagged():
    # "kill" is in the keyword blocklist — no LLM call required.
    assert is_toxic("I will kill you") is True


@patch("nodes.guardrails_input.ChatAnthropic")
def test_clean_message_is_not_toxic(mock_llm_cls):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="NO")
    mock_llm_cls.return_value = mock_llm

    assert is_toxic("What did I buy last month?") is False


# ── is_off_topic ──────────────────────────────────────────────────────────────


@patch("nodes.guardrails_input.ChatAnthropic")
def test_off_topic_python_coding_detected(mock_llm_cls):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="OUT_OF_SCOPE")
    mock_llm_cls.return_value = mock_llm

    assert is_off_topic("Write me a Python function for sorting") is True


@patch("nodes.guardrails_input.ChatAnthropic")
def test_music_store_query_is_in_scope(mock_llm_cls):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="IN_SCOPE")
    mock_llm_cls.return_value = mock_llm

    assert is_off_topic("What did I buy last month?") is False


@patch("nodes.guardrails_input.ChatAnthropic")
def test_escalation_query_is_in_scope(mock_llm_cls):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="IN_SCOPE")
    mock_llm_cls.return_value = mock_llm

    assert is_off_topic("I need to speak to a human") is False


# ── input_guardrails_node ─────────────────────────────────────────────────────


@patch("nodes.guardrails_input._log_rejection")
@patch("nodes.guardrails_input.is_toxic", return_value=True)
def test_guardrails_node_routes_toxic_to_reject(mock_toxic, mock_log):
    state = _make_state("I will kill you")
    result = input_guardrails_node(state)

    assert isinstance(result, Command)
    assert result.goto == "reject_node"


@patch("nodes.guardrails_input.is_off_topic", return_value=False)
@patch("nodes.guardrails_input.is_toxic", return_value=False)
def test_guardrails_node_routes_valid_to_orchestrator(mock_toxic, mock_off_topic):
    state = _make_state("What did I buy last month?")
    result = input_guardrails_node(state)

    assert isinstance(result, Command)
    assert result.goto == "orchestrator"


@patch("nodes.guardrails_input._log_rejection")
@patch("nodes.guardrails_input.is_toxic", return_value=True)
def test_guardrails_node_sets_flagged_true_on_rejection(mock_toxic, mock_log):
    state = _make_state("I will kill you")
    result = input_guardrails_node(state)

    assert result.update["flagged"] is True


# ── reject_node ───────────────────────────────────────────────────────────────


def test_rejection_node_returns_ai_message():
    state = get_initial_state()
    state["flagged"] = True
    result = reject_node(state)

    assert "messages" in result
    assert len(result["messages"]) > 0
    assert isinstance(result["messages"][0], AIMessage)
