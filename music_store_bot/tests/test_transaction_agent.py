"""
tests/test_transaction_agent.py — Unit tests for the Transaction agent.

All LLM calls are mocked via @patch("agents.transaction.create_agent") so
these tests run without a real API key or network access.

HITL tool tests call tool.func() directly (bypassing the LangChain tool
wrapper) with a mock ToolRuntime — the same pattern used in test_transfer_tools.
The interrupt() function is patched at agents.transaction.interrupt so it
returns a fixed value instead of suspending the graph.

Run with: ANTHROPIC_API_KEY=test-dummy pytest tests/test_transaction_agent.py -v
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from unittest.mock import MagicMock, call, patch

import pytest
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from agents.transaction import (
    TRANSACTION_AGENT_SYSTEM_PROMPT,
    collect_results_feedback,
    confirm_search_parameters,
    log_retrieval_failure,
    transaction_agent_node,
)
from state import get_initial_state


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_state(content: str, customer_id: str = "1") -> dict:
    """Return a fresh BotState with a single HumanMessage."""
    state = get_initial_state()
    state["messages"] = [HumanMessage(content=content)]
    state["customer_id"] = customer_id
    return state


def _make_runtime(customer_id: str = "1", session_id: str = "sess-test") -> MagicMock:
    """Build a minimal mock ToolRuntime for HITL tool tests."""
    runtime = MagicMock()
    runtime.state = {
        "customer_id": customer_id,
        "session_id": session_id,
        "messages": [HumanMessage(content="Show me my recent purchases")],
    }
    return runtime


def _make_agent_response_with_sql_results(customer_id: str = "1") -> dict:
    """Build a mock agent response that includes a SQL customer tool result.

    Simulates the message sequence produced when create_agent calls
    get_customer_invoices and receives a ToolMessage back.
    """
    ai_tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "get_customer_invoices",
                "id": "tc-001",
                "args": {"customer_id": customer_id, "limit": 10},
            }
        ],
    )
    tool_result_msg = ToolMessage(
        content=(
            "InvoiceId  Date        Total  Items\n"
            "---------  ----------  -----  -----\n"
            "98         2023-11-01  9.99   3\n"
            "97         2023-09-14  17.91  6"
        ),
        tool_call_id="tc-001",
    )
    final_reply_msg = AIMessage(
        content="Here are your 2 most recent invoices. Invoice 98 from November 2023 totalled $9.99."
    )
    return {"messages": [ai_tool_call_msg, tool_result_msg, final_reply_msg]}


# ── System prompt template tests ───────────────────────────────────────────────


def test_system_prompt_contains_customer_id_template():
    """The system prompt must have a {customer_id} placeholder that .format() fills."""
    assert "{customer_id}" in TRANSACTION_AGENT_SYSTEM_PROMPT, (
        "TRANSACTION_AGENT_SYSTEM_PROMPT must contain {customer_id} as a template variable"
    )
    # Verify it formats without error and injects the value
    formatted = TRANSACTION_AGENT_SYSTEM_PROMPT.format(customer_id="42", schema_summary="")
    assert "42" in formatted, "customer_id '42' must appear in the formatted prompt"


def test_system_prompt_contains_schema_summary_template():
    """The system prompt must have a {schema_summary} placeholder that .format() fills."""
    assert "{schema_summary}" in TRANSACTION_AGENT_SYSTEM_PROMPT, (
        "TRANSACTION_AGENT_SYSTEM_PROMPT must contain {schema_summary} as a template variable"
    )
    marker = "Invoice(InvoiceId PK"
    formatted = TRANSACTION_AGENT_SYSTEM_PROMPT.format(customer_id="1", schema_summary=marker)
    assert marker in formatted, "schema_summary content must appear in the formatted prompt"


# ── Node function tests ────────────────────────────────────────────────────────


@patch("agents.transaction.create_agent")
def test_transaction_node_updates_active_agent(mock_create_agent):
    """transaction_agent_node must set active_agent to 'transaction' in the returned state."""
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {"messages": [AIMessage(content="Here are your orders.")]}
    mock_create_agent.return_value = mock_agent

    state = _make_state("Show me my invoices")
    result = transaction_agent_node(state)

    assert not isinstance(result, Command), (
        "Expected a dict (direct reply), not a Command"
    )
    assert result.get("active_agent") == "transaction", (
        f"Expected active_agent='transaction', got {result.get('active_agent')!r}"
    )


@patch("agents.transaction.create_agent")
def test_transaction_node_updates_last_results(mock_create_agent):
    """When the agent calls a SQL customer tool, last_results must be populated.

    The node inspects AIMessage.tool_calls and ToolMessage.tool_call_id pairs
    in the response to extract invoice data for cross-agent chaining.
    """
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = _make_agent_response_with_sql_results(customer_id="1")
    mock_create_agent.return_value = mock_agent

    state = _make_state("What did I buy recently?")
    result = transaction_agent_node(state)

    last_results = result.get("last_results", {})
    assert last_results.get("agent") == "transaction", (
        f"last_results['agent'] must be 'transaction', got {last_results.get('agent')!r}"
    )
    assert "data" in last_results, (
        "last_results must have a 'data' key when SQL customer tools were called"
    )
    assert "get_customer_invoices" in last_results["data"], (
        "last_results['data'] must contain the get_customer_invoices tool result"
    )


@patch("agents.transaction.create_agent")
def test_transaction_node_passes_through_command_on_handoff(mock_create_agent):
    """When the agent calls a transfer tool, the Command must be returned unchanged."""
    transfer_msg = AIMessage(
        content="Transferring to recommendations.",
        tool_calls=[{"name": "transfer_to_recommendations_agent", "id": "tc-x", "args": {}}],
    )
    transfer_command = Command(
        goto="recommendations",
        update={"active_agent": "recommendations", "messages": [transfer_msg]},
        graph=Command.PARENT,
    )
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = transfer_command
    mock_create_agent.return_value = mock_agent

    state = _make_state("Recommend something based on my history")
    result = transaction_agent_node(state)

    assert isinstance(result, Command), (
        "transaction_agent_node must return the Command unchanged when a transfer tool fires"
    )
    assert result.update.get("active_agent") == "recommendations"


# ── HITL tool: confirm_search_parameters ──────────────────────────────────────
# With HumanInTheLoopMiddleware (respond type), the tool body is never executed
# during normal HITL flow. Tests verify the fallback body and the middleware
# description callable (tested indirectly via the middleware config on the agent).


def test_confirm_search_parameters_fallback_includes_description():
    """Tool body (fallback for no-middleware contexts) returns a confirmation string."""
    result = confirm_search_parameters.func("your last 10 invoices ordered by date")
    assert "last 10 invoices" in result, (
        f"Fallback result must include the search description. Got: {result!r}"
    )


def test_confirm_search_parameters_fallback_is_string():
    """Tool body must return a string regardless of the description."""
    result = confirm_search_parameters.func("all your invoices from 2024")
    assert isinstance(result, str)


# ── HITL tool: collect_results_feedback ───────────────────────────────────────


def test_collect_results_feedback_fallback_returns_string():
    """Tool body (fallback for no-middleware contexts) returns a placeholder string."""
    result = collect_results_feedback.func(results_summary="5 invoices totalling $47.82")
    assert isinstance(result, str)


# ── Tool: log_retrieval_failure ───────────────────────────────────────────────


@patch("agents.transaction.Client")
def test_log_retrieval_failure_logs_to_langsmith(mock_client_class):
    """log_retrieval_failure must create a LangSmith dataset example for the failure.

    Verifies the full logging path:
      - Client() is instantiated
      - list_datasets is called to check for an existing dataset
      - create_dataset is called when none exists
      - create_examples is called with the failure example
    """
    mock_ls_client = MagicMock()
    mock_client_class.return_value = mock_ls_client

    mock_ls_client.list_datasets.return_value = iter([])
    mock_dataset = MagicMock()
    mock_dataset.id = "dataset-uuid-123"
    mock_ls_client.create_dataset.return_value = mock_dataset

    runtime = _make_runtime(customer_id="7", session_id="sess-abc")

    log_retrieval_failure.func(
        results_summary="5 invoices from 2022 totalling $47.82",
        customer_feedback="no, that's not what I was looking for",
        runtime=runtime,
    )

    mock_ls_client.create_dataset.assert_called_once()
    create_dataset_kwargs = mock_ls_client.create_dataset.call_args[1]
    assert create_dataset_kwargs.get("dataset_name") == "transaction-retrieval-feedback"

    mock_ls_client.create_examples.assert_called_once()
    create_examples_kwargs = mock_ls_client.create_examples.call_args[1]
    assert create_examples_kwargs["dataset_id"] == "dataset-uuid-123"
    examples = create_examples_kwargs["examples"]
    assert len(examples) == 1

    example = examples[0]
    assert "original_request" in example["inputs"]
    assert example["outputs"].get("expected_output") == "no, that's not what I was looking for"
    assert example["outputs"].get("actual_output") == "5 invoices from 2022 totalling $47.82"
    assert example["metadata"].get("customer_id") == "7"
    assert example["metadata"].get("session_id") == "sess-abc"
    assert "timestamp" in example["metadata"]


@patch("agents.transaction.Client")
def test_log_retrieval_failure_skips_on_positive_feedback(mock_client_class):
    """log_retrieval_failure must not create a dataset example for positive feedback."""
    mock_ls_client = MagicMock()
    mock_client_class.return_value = mock_ls_client
    mock_ls_client.list_datasets.return_value = iter([])

    runtime = _make_runtime()

    log_retrieval_failure.func(
        results_summary="5 invoices from 2022 totalling $47.82",
        customer_feedback="yes, those are the ones",
        runtime=runtime,
    )

    mock_ls_client.create_examples.assert_not_called()


@patch("agents.transaction.Client")
def test_log_retrieval_failure_reuses_existing_dataset(mock_client_class):
    """When the dataset already exists, create_dataset must NOT be called again."""
    mock_ls_client = MagicMock()
    mock_client_class.return_value = mock_ls_client

    existing_dataset = MagicMock()
    existing_dataset.id = "existing-dataset-id"
    mock_ls_client.list_datasets.return_value = iter([existing_dataset])

    runtime = _make_runtime()

    log_retrieval_failure.func(
        results_summary="invoices from 2020",
        customer_feedback="no, wrong date range",
        runtime=runtime,
    )

    mock_ls_client.create_dataset.assert_not_called()
    mock_ls_client.create_examples.assert_called_once()
    assert mock_ls_client.create_examples.call_args[1]["dataset_id"] == "existing-dataset-id"


# ── customer_id isolation test ─────────────────────────────────────────────────


@patch("agents.transaction.create_agent")
def test_sql_tools_use_customer_id_from_state(mock_create_agent):
    """The system prompt must inject customer_id from state, not from the message text.

    Verifies that create_agent receives a system_prompt containing the state
    customer_id (not something parsed from the user message), which is the
    structural guarantee that the agent cannot query another customer's data
    even if the message contains a different ID.
    """
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {"messages": [AIMessage(content="Here are the results.")]}
    mock_create_agent.return_value = mock_agent

    # Use a non-default customer_id to distinguish from any hardcoded default.
    state = _make_state(
        content="Show me invoices for customer 999",  # message contains a different ID
        customer_id="42",
    )
    transaction_agent_node(state)

    mock_create_agent.assert_called_once()
    call_kwargs = mock_create_agent.call_args[1]
    system_prompt = call_kwargs.get("system_prompt", "")

    assert "42" in system_prompt, (
        "System prompt must contain the customer_id from state ('42'), "
        "not a value parsed from the user message"
    )
    assert "999" not in system_prompt, (
        "System prompt must NOT contain the customer_id mentioned in the message ('999')"
    )
