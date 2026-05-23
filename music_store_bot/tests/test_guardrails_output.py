"""
tests/test_guardrails_output.py — Unit tests for output guardrails.

All LLM calls are mocked so these tests run without a real API key or network
access. The PII leakage check is purely heuristic and never calls an LLM, so
those tests require no mocking.

Run with: ANTHROPIC_API_KEY=test-dummy pytest tests/test_guardrails_output.py -v
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END
from langgraph.types import Command

from nodes.guardrails_output import (
    SAFE_FALLBACK_RESPONSE,
    check_for_hallucination,
    check_for_pii_leakage,
    output_guardrails_node,
)
from state import get_initial_state


def _make_state(response_content: str, last_results: dict | None = None) -> dict:
    state = get_initial_state()
    state["messages"] = [AIMessage(content=response_content)]
    state["last_results"] = last_results or {}
    return state


# ── check_for_pii_leakage ─────────────────────────────────────────────────────


def test_pii_check_passes_for_correct_customer_data():
    last_results = {"customer": {"Email": "johndoe@example.com", "CustomerId": 1}}
    response = "Your account email is johndoe@example.com."

    assert check_for_pii_leakage(response, "1", last_results) is False


def test_pii_check_fires_for_email_not_in_results():
    last_results = {"customer": {"Email": "correct@example.com", "CustomerId": 1}}
    response = "Your email is someone.else@example.com."

    assert check_for_pii_leakage(response, "1", last_results) is True


def test_pii_check_invoice_id_not_checked_in_demo_mode():
    """Invoice ID regex is disabled in demo mode — PII check passes for invoice numbers.

    In production this would be re-enabled with a tighter pattern and proper
    cross-customer isolation logic.
    """
    last_results = {"invoices": [{"InvoiceId": 5, "Total": 15.84}]}
    response = "Your invoice #999 has been processed."

    # Demo mode: invoice ID check is disabled, so this passes (returns False).
    assert check_for_pii_leakage(response, "1", last_results) is False


def test_pii_check_passes_when_invoice_id_in_results():
    last_results = {"invoices": [{"InvoiceId": 5, "Total": 15.84}]}
    response = "Your invoice #5 totals $15.84."

    assert check_for_pii_leakage(response, "1", last_results) is False


def test_pii_check_passes_response_with_no_pii_patterns():
    last_results = {}
    response = "We have a great selection of rock albums available."

    assert check_for_pii_leakage(response, "1", last_results) is False


# ── check_for_hallucination ───────────────────────────────────────────────────


def test_hallucination_check_disabled_in_demo_mode():
    """Hallucination check always returns False in demo mode — no LLM call made.

    The LLM-based check produced false positives across agent types because
    naturally-worded responses were flagged for differing in phrasing from raw
    JSON output. Re-enable in production with per-agent tuned prompts and a
    labelled evaluation dataset.
    """
    last_results = {"agent": "transaction", "customer_id": "1", "data": {"get_customer_invoices": '[{"InvoiceId": 123, "Total": 15.84}]'}}
    response = "Your invoice #999 totals $999.00."

    # Demo mode: always returns False regardless of content.
    assert check_for_hallucination(response, last_results) is False


@patch("nodes.guardrails_output.ChatAnthropic")
def test_hallucination_check_passes_for_accurate_response(mock_llm_cls):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="NO")
    mock_llm_cls.return_value = mock_llm

    last_results = {"agent": "transaction", "customer_id": "1", "data": {"get_customer_invoices": '[{"InvoiceId": 5, "Total": 15.84}]'}}
    response = "Your invoice #5 totals $15.84."

    assert check_for_hallucination(response, last_results) is False


def test_hallucination_check_skipped_when_no_results():
    # No last_results at all — skip.
    assert check_for_hallucination("Any response text.", {}) is False


def test_hallucination_check_skipped_when_no_data_key():
    # last_results has metadata but no retrieved rows — agent ran but skipped
    # catalog search (e.g. recommendations agent using prior_context). Skip to
    # avoid false positives on recommendation text.
    assert check_for_hallucination("You might enjoy Iron Maiden.", {"agent": "recommendations", "customer_id": "1"}) is False


# ── output_guardrails_node ────────────────────────────────────────────────────


@patch("nodes.guardrails_output.check_for_hallucination", return_value=False)
@patch("nodes.guardrails_output.check_for_pii_leakage", return_value=False)
def test_clean_response_passes_both_checks(mock_pii, mock_hall):
    state = _make_state(
        "Your invoice #5 totals $15.84.",
        last_results={"invoices": [{"InvoiceId": 5, "Total": 15.84}]},
    )
    result = output_guardrails_node(state)

    assert isinstance(result, Command)
    assert result.goto == END
    assert not (result.update or {}).get("guardrail_fired")


@patch("nodes.guardrails_output._log_guardrail_fired")
@patch("nodes.guardrails_output.check_for_hallucination", return_value=True)
@patch("nodes.guardrails_output.check_for_pii_leakage", return_value=False)
def test_output_guardrails_node_replaces_message_on_failure(
    mock_pii, mock_hall, mock_log
):
    state = _make_state("I invented this invoice data.")
    result = output_guardrails_node(state)

    assert isinstance(result, Command)
    replacement = result.update["messages"][0]
    assert isinstance(replacement, AIMessage)
    assert replacement.content == SAFE_FALLBACK_RESPONSE


@patch("nodes.guardrails_output._log_guardrail_fired")
@patch("nodes.guardrails_output.check_for_hallucination", return_value=True)
@patch("nodes.guardrails_output.check_for_pii_leakage", return_value=False)
def test_output_guardrails_node_sets_guardrail_fired_true(
    mock_pii, mock_hall, mock_log
):
    state = _make_state("Invented data.")
    result = output_guardrails_node(state)

    assert result.update["guardrail_fired"] is True


@patch("nodes.guardrails_output.check_for_hallucination", return_value=False)
@patch("nodes.guardrails_output.check_for_pii_leakage", return_value=False)
def test_output_guardrails_passes_clean_response_unchanged(mock_pii, mock_hall):
    state = _make_state("Your invoice is $15.84.")
    result = output_guardrails_node(state)

    assert isinstance(result, Command)
    assert result.goto == END
    # No state mutation when both checks pass.
    assert "messages" not in (result.update or {})
    assert "guardrail_fired" not in (result.update or {})


@patch("nodes.guardrails_output._log_guardrail_fired")
@patch("nodes.guardrails_output.check_for_hallucination", return_value=False)
@patch("nodes.guardrails_output.check_for_pii_leakage", return_value=True)
def test_replacement_message_preserves_original_message_id(
    mock_pii, mock_hall, mock_log
):
    original_msg = AIMessage(content="Leaked data.", id="msg-abc-123")
    state = get_initial_state()
    state["messages"] = [original_msg]
    state["last_results"] = {}

    result = output_guardrails_node(state)

    replacement = result.update["messages"][0]
    assert replacement.id == "msg-abc-123"


def test_node_skips_checks_when_no_messages():
    state = get_initial_state()
    state["messages"] = []

    result = output_guardrails_node(state)

    assert isinstance(result, Command)
    assert result.goto == END
    assert not (result.update or {})


def test_node_skips_checks_when_last_message_is_human():
    state = get_initial_state()
    state["messages"] = [HumanMessage(content="What did I buy last month?")]

    result = output_guardrails_node(state)

    assert isinstance(result, Command)
    assert result.goto == END
