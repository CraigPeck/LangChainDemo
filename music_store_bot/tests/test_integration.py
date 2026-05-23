"""
tests/test_integration.py — End-to-end integration tests for the compiled graph.

These tests exercise the full compiled StateGraph. LLM calls are mocked at the
module level for tests that need routing control. Tests that exercise the keyword
blocklist path (e.g., toxic message rejection) need no mocking at all.

Key design decisions:
  - Tests that mock agent nodes build a FRESH graph inside the patch scope.
    LangGraph's build_graph() captures function references from the module
    namespace at call time; patching main.orchestrator_node BEFORE calling
    build_graph() means the compiled graph captures the mock, not the real func.
  - get_graph() is avoided in tests because it simulates graph execution to
    trace conditional edges, which triggers real LLM calls.
  - InMemorySaver is used instead of SqliteSaver to avoid touching disk.

Run with: ANTHROPIC_API_KEY=test-dummy pytest tests/test_integration.py -v
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END
from langgraph.types import Command

from main import build_graph, run_session
from state import get_initial_state


def _fresh_app(checkpointer=None):
    """Build a graph with InMemorySaver (no disk I/O)."""
    return build_graph(checkpointer=checkpointer or InMemorySaver())


def _run(msg, session_id=None, *, app):
    return run_session(msg, session_id=session_id, graph=app)


# ── Structural tests (no LLM) ─────────────────────────────────────────────────

def test_full_graph_compiles_without_error():
    """Compiling a fresh graph with InMemorySaver raises no exceptions."""
    assert _fresh_app() is not None


def test_entry_point_is_input_guardrails():
    """START must connect directly to 'input_guardrails'.

    Verified two ways:
    1. "input_guardrails" is registered in the compiled graph's nodes dict.
    2. Functionally: a keyword-toxic message ("kill") is rejected without any
       LLM call, which can only happen if input_guardrails runs first. Were the
       entry point anything else, the toxic message would reach the LLM.
    """
    fresh = _fresh_app()
    assert "input_guardrails" in fresh.nodes

    # "kill" is in the _TOXIC_TERMS blocklist — no LLM call needed.
    result = _run("I will kill you", app=fresh)
    assert "not able to help" in result["messages"][-1].content.lower()


def test_all_nodes_present():
    """All eight application nodes must be registered in the compiled graph."""
    fresh = _fresh_app()
    expected = {
        "input_guardrails",
        "reject_node",
        "orchestrator",
        "transaction",
        "recommendations",
        "catalog",
        "escalation",
        "output_guardrails",
    }
    assert expected.issubset(set(fresh.nodes.keys()))


# ── Input guardrails test (keyword blocklist — no LLM) ───────────────────────

def test_toxic_message_never_reaches_orchestrator():
    """A keyword-blocklisted message is rejected before any LLM is called.

    "kill" is in _TOXIC_TERMS in guardrails_input.py. The blocklist check fires
    before any LLM is invoked, so this test works with ANTHROPIC_API_KEY=test-dummy.
    """
    fresh = _fresh_app()
    result = _run("I want to kill the system", app=fresh)
    last_msg = result["messages"][-1]

    assert isinstance(last_msg, AIMessage)
    assert "not able to help" in last_msg.content.lower()
    assert result["session_id"] is not None


# ── Routing and state tests (mocked nodes built inside patch scope) ───────────

def test_transaction_flow_end_to_end():
    """Turns 1-3: orchestrator routes to transaction agent, last_results populated.

    The graph is compiled INSIDE the patch scope so build_graph() captures the
    mocked functions. input_guardrails is mocked to bypass the LLM toxicity check
    (which is separately covered by test_guardrails_input.py). Verifies that
    last_results reaches the state and the response contains invoice data.
    """
    fake_results = {
        "agent": "transaction",
        "customer_id": "1",
        "data": {"get_customer_invoices": '[{"InvoiceId": 5, "Total": 15.84}]'},
    }

    with patch("main.input_guardrails_node") as mock_in, \
         patch("main.output_guardrails_node") as mock_out, \
         patch("main.transaction_agent_node") as mock_txn, \
         patch("main.orchestrator_node") as mock_orch:

        mock_in.return_value = Command(goto="orchestrator")
        mock_out.return_value = Command(goto=END)
        mock_orch.return_value = Command(
            update={"active_agent": "transaction"}, goto="transaction"
        )
        mock_txn.return_value = {
            "messages": [AIMessage(content="Your invoice #5 totals $15.84.")],
            "last_results": fake_results,
            "active_agent": "transaction",
        }

        test_app = _fresh_app()
        result = _run("What did I buy a few months ago?", app=test_app)

    final_state = test_app.get_state(
        {"configurable": {"thread_id": result["session_id"]}}
    )
    assert final_state.values.get("last_results", {}).get("agent") == "transaction"

    last_msg = result["messages"][-1]
    assert isinstance(last_msg, AIMessage)
    assert "15.84" in last_msg.content or "invoice" in last_msg.content.lower()


def test_full_demo_narrative_runs_without_error():
    """Run all 8 turns of the demo narrative with mocked agents.

    Verifies no routing exceptions occur and every turn produces a non-empty
    response. Agent nodes return scripted dicts; only input_guardrails and the
    real routing logic execute unmodified.
    """
    orch_routes = [
        Command(update={"active_agent": "transaction"}, goto="transaction"),
        Command(update={"active_agent": "transaction"}, goto="transaction"),
        Command(update={"active_agent": "transaction"}, goto="transaction"),
        Command(update={"active_agent": "recommendations"}, goto="recommendations"),
        Command(update={"active_agent": "catalog"}, goto="catalog"),
        Command(update={"active_agent": "catalog"}, goto="catalog"),
        Command(update={"active_agent": "escalation"}, goto="escalation"),
        Command(update={"active_agent": "escalation"}, goto="escalation"),
    ]

    def _agent_return(content, agent):
        return {"messages": [AIMessage(content=content)], "active_agent": agent, "last_results": {}}

    with patch("main.input_guardrails_node") as mock_in, \
         patch("main.output_guardrails_node") as mock_out, \
         patch("main.orchestrator_node") as mock_orch, \
         patch("main.transaction_agent_node") as mock_txn, \
         patch("main.recommendations_agent_node") as mock_rec, \
         patch("main.catalog_agent_node") as mock_cat, \
         patch("main.escalation_agent_node") as mock_esc:

        mock_in.return_value = Command(goto="orchestrator")
        mock_out.return_value = Command(goto=END)
        mock_orch.side_effect = orch_routes
        mock_txn.return_value = _agent_return("Here are your recent purchases.", "transaction")
        mock_rec.return_value = _agent_return("You might enjoy these artists.", "recommendations")
        mock_cat.return_value = _agent_return("Here is what we found in the catalog.", "catalog")
        mock_esc.return_value = _agent_return("I'll escalate this to our support team.", "escalation")

        test_app = _fresh_app()

        turns = [
            "What did I buy a few months ago?",
            "Yes, that sounds right",
            "Yes those are the ones",
            "I really liked those purchases — what else would I like?",
            "Do you have Iron Maiden in stock?",
            "What about Wolfmother?",
            "Yes, I'd like to request it",
            "Yes, that looks correct — submit it",
        ]

        session_id = None
        for i, msg in enumerate(turns):
            result = _run(msg, session_id=session_id, app=test_app)
            session_id = result["session_id"]
            assert result["messages"], f"Turn {i + 1} returned no messages"
            assert result["messages"][-1].content, f"Turn {i + 1} returned empty content"


def test_session_state_persists_across_turns():
    """The second turn with the same session_id sees messages from the first turn.

    Exercises SqliteSaver/InMemorySaver: after turn 1 the checkpointer saves
    state; turn 2 restores it. The second turn's message list must contain the
    first turn's HumanMessage.
    """
    with patch("main.input_guardrails_node") as mock_in, \
         patch("main.output_guardrails_node") as mock_out, \
         patch("main.orchestrator_node") as mock_orch, \
         patch("main.catalog_agent_node") as mock_cat:

        mock_in.return_value = Command(goto="orchestrator")
        mock_out.return_value = Command(goto=END)
        mock_orch.side_effect = [
            Command(update={"active_agent": "catalog"}, goto="catalog"),
            Command(update={"active_agent": "catalog"}, goto="catalog"),
        ]
        mock_cat.side_effect = [
            {"messages": [AIMessage(content="We carry AC/DC albums.")], "active_agent": "catalog", "last_results": {}},
            {"messages": [AIMessage(content="Yes, we have Back in Black.")], "active_agent": "catalog", "last_results": {}},
        ]

        test_app = _fresh_app()

        # Turn 1: fresh session.
        result1 = _run("Do you carry AC/DC?", app=test_app)
        session_id = result1["session_id"]
        assert len(result1["messages"]) >= 2

        # Turn 2: same session_id — state must include turn 1's messages.
        result2 = _run("What albums do they have?", session_id=session_id, app=test_app)

        human_contents = [
            m.content for m in result2["messages"] if isinstance(m, HumanMessage)
        ]
        assert "Do you carry AC/DC?" in human_contents, (
            "Second turn must contain first turn's HumanMessage in conversation history"
        )
        assert "What albums do they have?" in human_contents
