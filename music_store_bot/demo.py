"""
demo.py — End-to-end demo script for the Music Store Bot.

Simulates the complete customer flow in sequence to verify the system works
before a live demo. Run from the music_store_bot/ directory:

    python demo.py

Each turn demonstrates a specific capability. LangSmith features to watch are
called out in comments on each turn. The same session_id is threaded through
all 8 turns so the entire conversation appears as a single trace group in
LangSmith, making multi-turn context visible in Studio's Chat mode.

Prerequisites:
  ANTHROPIC_API_KEY=<your key>
  LANGSMITH_API_KEY=<your key> (optional — traces appear if set)
  LANGSMITH_TRACING=true       (optional — enable trace upload)
  DATABASE_PATH=chinook.db     (default, relative to music_store_bot/)
"""

import sqlite3
import sys
import os

# Allow running from the music_store_bot/ directory directly.
sys.path.insert(0, os.path.dirname(__file__))

import config
from database import initialise_database
from langgraph.checkpoint.sqlite import SqliteSaver
from main import build_graph, run_session

# Build a local graph with SqliteSaver so HITL interrupts (confirm_search_parameters,
# collect_results_feedback, review_and_submit_form) can suspend and resume across turns.
# The module-level `app` in main.py has no checkpointer (required for langgraph dev /
# LangSmith Studio compatibility), so we create a separate instance here.
_demo_app = build_graph(
    checkpointer=SqliteSaver(
        sqlite3.connect(config.CHECKPOINT_DB_PATH, check_same_thread=False)
    )
)


def _print_turn(turn_number: int, user_msg: str, bot_response: str) -> None:
    """Print one conversation turn with clear visual separation."""
    print(f"\n{'─' * 70}")
    print(f"Turn {turn_number}")
    print(f"{'─' * 70}")
    print(f"  You: {user_msg}")
    print(f"  Bot: {bot_response}")


def run_demo() -> None:
    """Execute the full 8-turn demo narrative."""
    initialise_database()

    print("=" * 70)
    print("  Music Store Bot — End-to-End Demo")
    print("  (All turns run against the compiled LangGraph app)")
    print("=" * 70)

    session_id = None  # will be set after Turn 1 and reused for all turns

    # ── Turn 1: Transaction lookup ────────────────────────────────────────────
    # CAPABILITY: Transaction agent — SQL-backed invoice lookup.
    # HITL:       The Transaction agent calls confirm_search_parameters(), which
    #             triggers interrupt() and pauses the graph. The response here is
    #             the agent's confirmation question, not the query results.
    # LANGSMITH:  In the trace, look for the "HITL: Pre-Query Confirmation" span
    #             — it shows the planned search description. The graph pauses
    #             here; the next turn resumes from the checkpoint.
    msg1 = "What did I buy a few months ago?"
    result1 = run_session(msg1, graph=_demo_app)
    session_id = result1["session_id"]
    _print_turn(1, msg1, result1["messages"][-1].content)

    # ── Turn 2: HITL confirmation response ────────────────────────────────────
    # CAPABILITY: Human-in-the-loop resumption via checkpointer.
    # HITL:       This message resumes the graph from the interrupt in Turn 1.
    #             The interrupt() call in confirm_search_parameters returns this
    #             message as the "yes" signal. The agent then runs the SQL query.
    #             After presenting results, it calls collect_results_feedback()
    #             and triggers a second interrupt (pause again for Turn 3).
    # LANGSMITH:  The trace resumes on the same thread_id. LangSmith shows the
    #             full HITL sequence: interrupt → pause → resume → SQL tool call
    #             → results. The thread ID groups Turns 1 and 2 as one conversation.
    msg2 = "Yes, that sounds right"
    result2 = run_session(msg2, session_id=session_id, graph=_demo_app)
    _print_turn(2, msg2, result2["messages"][-1].content)

    # ── Turn 3: Post-results feedback ─────────────────────────────────────────
    # CAPABILITY: LangSmith evaluation dataset capture.
    # HITL:       This message resumes from the collect_results_feedback interrupt.
    #             A satisfied response prevents a dataset example from being
    #             logged. A dissatisfied response would log the failure to the
    #             "transaction-retrieval-feedback" LangSmith dataset for later
    #             evaluation runs.
    # LANGSMITH:  Navigate to Datasets → "transaction-retrieval-feedback" to see
    #             logged failures from prior demo runs. These form the ground-truth
    #             evaluation set for query generation quality.
    msg3 = "Yes those are the ones"
    result3 = run_session(msg3, session_id=session_id, graph=_demo_app)
    _print_turn(3, msg3, result3["messages"][-1].content)

    # ── Turn 4: Recommendations based on purchase history ─────────────────────
    # CAPABILITY: Agent handoff — Transaction → Recommendations via Command.
    #             Cross-agent context passing: last_results populated by Turn 2
    #             is read by the Recommendations agent without re-querying the DB.
    # LANGSMITH:  The trace shows the transfer_to_recommendations_agent tool call
    #             (with reason parameter) as a child span of the Transaction agent
    #             node. Then the Recommendations agent node begins. The handoff
    #             reason is human-readable and queryable in LangSmith.
    msg4 = "I really liked those purchases — what else would I like?"
    result4 = run_session(msg4, session_id=session_id, graph=_demo_app)
    _print_turn(4, msg4, result4["messages"][-1].content)

    # ── Turn 5: Catalog search — item found ───────────────────────────────────
    # CAPABILITY: Catalog agent — direct SQL catalog search, no HITL.
    #             Demonstrates the clean Recommendations → Catalog handoff.
    # LANGSMITH:  Catalog agent trace shows a clean tool call → results path with
    #             no interrupt() events. Compare to Transaction agent traces that
    #             show interrupt events. The difference in trace shape tells the
    #             architectural story of when HITL adds value vs. adds friction.
    msg5 = "Do you have Iron Maiden in stock?"
    result5 = run_session(msg5, session_id=session_id, graph=_demo_app)
    _print_turn(5, msg5, result5["messages"][-1].content)

    # ── Turn 6: Catalog search — item not found ───────────────────────────────
    # CAPABILITY: Catalog agent handling a miss — offers escalation.
    #             The Catalog agent is designed to offer transfer_to_escalation_agent
    #             when a search returns no results, turning a dead end into a
    #             productive next step.
    # LANGSMITH:  Look for the catalog search tool call returning empty results,
    #             followed by the agent's escalation offer. If the agent calls
    #             transfer_to_escalation_agent, the handoff Command appears as a
    #             child span of the Catalog agent node.
    msg6 = "What about Wolfmother?"
    result6 = run_session(msg6, session_id=session_id, graph=_demo_app)
    _print_turn(6, msg6, result6["messages"][-1].content)

    # ── Turn 7: Customer requests escalation ──────────────────────────────────
    # CAPABILITY: Escalation agent — form population from session context.
    #             The unresolved_request field in BotState is auto-populated so
    #             the Escalation agent can pre-fill the support form without
    #             asking the customer to repeat themselves.
    # LANGSMITH:  The state update (unresolved_request) is visible in the
    #             transfer_to_escalation_agent Command's update dict. In Studio's
    #             State panel, watch unresolved_request change from "" to the
    #             customer's request description.
    msg7 = "Yes, I'd like to request it"
    result7 = run_session(msg7, session_id=session_id, graph=_demo_app)
    _print_turn(7, msg7, result7["messages"][-1].content)

    # ── Turn 8: HITL form review and submission ───────────────────────────────
    # CAPABILITY: Escalation agent HITL — review_and_submit_form tool.
    #             The agent presents the pre-populated form and waits for the
    #             customer to confirm before "submitting" (simulated for demo).
    # LANGSMITH:  The trace shows the review_and_submit_form tool's interrupt()
    #             event — the customer reviews the form data, confirms, and the
    #             graph resumes. This is the most trust-building HITL moment:
    #             the customer controls what gets sent on their behalf.
    #             The trace for this session (all 8 turns) forms the complete
    #             narrative from browsing → recommendations → catalog → escalation.
    msg8 = "Yes, that looks correct — submit it"
    result8 = run_session(msg8, session_id=session_id, graph=_demo_app)
    _print_turn(8, msg8, result8["messages"][-1].content)

    print(f"\n{'=' * 70}")
    print(f"  Demo complete. Session ID: {session_id}")
    print(f"  View this session's traces at: https://smith.langchain.com")
    print(f"  Search for thread_id = {session_id}")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    run_demo()
