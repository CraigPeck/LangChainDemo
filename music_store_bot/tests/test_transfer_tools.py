"""
tests/test_transfer_tools.py — Unit tests for the agent transfer tools.

These tests verify that each transfer tool returns a correctly structured LangGraph
Command object with the expected goto target and state updates. They run without a
real LangGraph runtime, using a lightweight mock for ToolRuntime.

The tests do NOT call tool.invoke() (which would require a full LangGraph execution
context for ToolRuntime injection). Instead they call tool.func() to reach the
underlying Python function directly, passing a mock runtime.

Run with: ANTHROPIC_API_KEY=test-dummy pytest tests/test_transfer_tools.py -v
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from unittest.mock import MagicMock

from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from tools.transfer_tools import (
    ORCHESTRATOR_TRANSFER_TOOLS,
    transfer_to_catalog_agent,
    transfer_to_escalation_agent,
    transfer_to_orchestrator,
    transfer_to_recommendations_agent,
    transfer_to_transaction_agent,
)


def _make_runtime(
    messages=None, tool_call_id: str = "test-call-id-123"
) -> MagicMock:
    """Build a minimal mock ToolRuntime sufficient for all transfer tools.

    Each transfer tool needs runtime.tool_call_id (to construct the ToolMessage)
    and runtime.state["messages"] (to find the last AIMessage to include in the
    handoff pair).
    """
    runtime = MagicMock()
    runtime.tool_call_id = tool_call_id
    runtime.state = {
        "messages": messages if messages is not None else [AIMessage(content="Hello")]
    }
    return runtime


# ── Return type and goto tests ─────────────────────────────────────────────────

def test_transfer_to_orchestrator_returns_command():
    """transfer_to_orchestrator must return a Command routed to the orchestrator node."""
    runtime = _make_runtime()
    result = transfer_to_orchestrator.func(reason="task complete", runtime=runtime)

    assert isinstance(result, Command), (
        f"Expected Command, got {type(result)}"
    )
    assert result.goto == "orchestrator", (
        f"Expected goto='orchestrator', got goto={result.goto!r}"
    )


def test_transfer_to_transaction_updates_active_agent():
    """transfer_to_transaction_agent must set active_agent to 'transaction' in the Command update."""
    runtime = _make_runtime()
    result = transfer_to_transaction_agent.func(
        reason="customer asked about invoices", runtime=runtime
    )

    assert isinstance(result, Command)
    assert result.goto == "transaction"
    assert result.update is not None, "Command must carry a state update"
    assert result.update.get("active_agent") == "transaction", (
        f"Expected active_agent='transaction', got {result.update.get('active_agent')!r}"
    )


def test_transfer_to_escalation_stores_unresolved_request():
    """transfer_to_escalation_agent must store unresolved_request in the Command update."""
    runtime = _make_runtime()
    unresolved = "Customer wants a refund on invoice 42"

    result = transfer_to_escalation_agent.func(
        reason="refund request beyond bot capabilities",
        unresolved_request=unresolved,
        runtime=runtime,
    )

    assert isinstance(result, Command)
    assert result.goto == "escalation"
    assert result.update is not None
    assert result.update.get("active_agent") == "escalation"
    assert result.update.get("unresolved_request") == unresolved, (
        f"Expected unresolved_request={unresolved!r}, "
        f"got {result.update.get('unresolved_request')!r}"
    )


def test_transfer_to_recommendations_with_context_adds_message():
    """When context is provided, the context must appear in the ToolMessage (not a HumanMessage).

    Context is embedded in the ToolMessage rather than a separate HumanMessage so
    that it does not render as a spurious 'HUMAN' bubble in LangSmith Studio.
    """
    context_text = "customer just viewed invoice 42 which contained AC/DC tracks"
    runtime = _make_runtime()

    result = transfer_to_recommendations_agent.func(
        reason="customer asked for similar recommendations",
        runtime=runtime,
        context=context_text,
    )

    assert isinstance(result, Command)
    assert result.goto == "recommendations"
    assert result.update is not None

    messages = result.update.get("messages", [])
    # Context must be in the ToolMessage, not a separate HumanMessage.
    tool_msgs_with_context = [
        msg for msg in messages
        if isinstance(msg, ToolMessage) and context_text in msg.content
    ]
    assert len(tool_msgs_with_context) == 1, (
        f"Expected context embedded in ToolMessage, found {len(tool_msgs_with_context)}. "
        f"Messages: {[m.content for m in messages]}"
    )
    human_msgs_with_context = [
        msg for msg in messages
        if isinstance(msg, HumanMessage) and context_text in msg.content
    ]
    assert len(human_msgs_with_context) == 0, (
        "Context must NOT appear in a HumanMessage — would show as a spurious "
        "'HUMAN' bubble in LangSmith Studio."
    )


def test_transfer_to_recommendations_without_context_omits_extra_message():
    """When context is empty, no additional context HumanMessage should be added."""
    runtime = _make_runtime()

    result = transfer_to_recommendations_agent.func(
        reason="customer asked for recommendations",
        runtime=runtime,
        context="",
    )

    assert isinstance(result, Command)
    messages = result.update.get("messages", [])
    # Should have exactly AIMessage + ToolMessage pair, no extra HumanMessage
    human_context_messages = [
        msg for msg in messages
        if isinstance(msg, HumanMessage) and "[Context from previous agent]" in msg.content
    ]
    assert len(human_context_messages) == 0, (
        "No context HumanMessage should be added when context is empty"
    )


def test_all_orchestrator_transfer_tools_are_present():
    """ORCHESTRATOR_TRANSFER_TOOLS must contain exactly the four agent transfer tools."""
    expected_names = {
        "transfer_to_transaction_agent",
        "transfer_to_recommendations_agent",
        "transfer_to_catalog_agent",
        "transfer_to_escalation_agent",
    }
    actual_names = {t.name for t in ORCHESTRATOR_TRANSFER_TOOLS}

    assert actual_names == expected_names, (
        f"ORCHESTRATOR_TRANSFER_TOOLS mismatch.\n"
        f"  Missing: {expected_names - actual_names}\n"
        f"  Extra:   {actual_names - expected_names}"
    )
    assert len(ORCHESTRATOR_TRANSFER_TOOLS) == 4, (
        f"Expected 4 orchestrator transfer tools, got {len(ORCHESTRATOR_TRANSFER_TOOLS)}"
    )


# ── Message pair integrity tests ───────────────────────────────────────────────

def test_transfer_tools_include_ai_and_tool_message_pair():
    """Each transfer tool must include the AIMessage + ToolMessage pair in the update.

    This verifies the context engineering requirement: the receiving agent must see
    a valid conversation history where every tool call has a corresponding response.
    """
    ai_msg = AIMessage(content="I'll transfer you now", id="msg-1")
    runtime = _make_runtime(messages=[ai_msg], tool_call_id="call-abc")

    result = transfer_to_catalog_agent.func(reason="catalog search requested", runtime=runtime)

    messages = result.update.get("messages", [])
    ai_messages = [m for m in messages if isinstance(m, AIMessage)]
    tool_messages = [m for m in messages if isinstance(m, ToolMessage)]

    assert len(ai_messages) >= 1, "Must include the triggering AIMessage"
    assert len(tool_messages) == 1, "Must include exactly one ToolMessage response"
    assert tool_messages[0].tool_call_id == "call-abc", (
        "ToolMessage tool_call_id must match runtime.tool_call_id"
    )


def test_transfer_uses_command_parent_graph():
    """All transfer tools must use graph=Command.PARENT for subgraph navigation."""
    runtime = _make_runtime()

    for transfer_fn, kwargs in [
        (transfer_to_orchestrator, {"reason": "done"}),
        (transfer_to_transaction_agent, {"reason": "invoices"}),
        (transfer_to_catalog_agent, {"reason": "search"}),
        (transfer_to_escalation_agent, {"reason": "refund", "unresolved_request": "want refund"}),
        (transfer_to_recommendations_agent, {"reason": "recs"}),
    ]:
        result = transfer_fn.func(runtime=runtime, **kwargs)
        assert result.graph == Command.PARENT, (
            f"{transfer_fn.name} must use graph=Command.PARENT for subgraph routing, "
            f"got graph={result.graph!r}"
        )
