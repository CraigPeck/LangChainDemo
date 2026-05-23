"""
main.py — Graph assembly, compilation, and application entry point.

Architecture overview
=====================
This file is the capstone of a layered architecture. Every other module in the
project implements a single concern (state schema, guardrails, individual agents,
tools). This file assembles those concerns into one compiled LangGraph StateGraph
and exposes it as `app`.

Layer map:
  Layer 0 — Foundation:  state.py (BotState, get_initial_state)
  Layer 1 — Data:        database.py, tools/sql_tools.py
  Layer 2 — Safety in:   nodes/guardrails_input.py  (toxicity, off-topic)
  Layer 2 — Routing:     nodes/orchestrator.py       (intent → specialist)
  Layer 3 — Specialist:  agents/transaction.py, agents/recommendations.py,
                         agents/catalog.py, agents/escalation.py
  Layer 3 — Handoffs:    tools/transfer_tools.py     (Command-based routing)
  Layer 4 — Safety out:  nodes/guardrails_output.py  (PII, hallucination)
  Layer 5 — Assembly:    main.py  ← you are here

Graph topology:

  START
    └─► input_guardrails
          ├─► [flagged]   ─► reject_node ─► END
          └─► [clean]     ─► orchestrator
                ├─► [Command: transfer]   ─► {transaction_agent |
                │                              recommendations_agent |
                │                              catalog_agent        |
                │                              escalation_agent}
                └─► [dict: clarifying]   ─► END
                      ↑ (agents may hand back to orchestrator via Command)
                    each agent ─► output_guardrails ─► END

Command-based routing vs. add_edge() — a note on LangGraph v1 behaviour
=========================================================================
The LangChain docs state: "Command only adds dynamic edges — static edges
defined with add_edge / addEdge still execute." This means that when an agent
node returns Command(goto="recommendations_agent"), LangGraph ALSO fires the
static add_edge("transaction_agent", "output_guardrails"). Both the target
agent AND output_guardrails run in the same superstep.

This is intentional: output_guardrails_node always checks whether the last
message is an AIMessage before running its checks. When a handoff fires, the
last message is a ToolMessage (the transfer acknowledgement), not an AIMessage,
so output_guardrails returns Command(goto=END) as a no-op. The target agent
then completes its turn, and the static edge fires output_guardrails again —
this time on the agent's real AIMessage response. The design is therefore
safe despite the parallel static-edge execution.

Conditional edges (add_conditional_edges) behave differently: they are
bypassed when a node returns Command. The routing function is only invoked when
the node returns a plain dict. This is why route_from_orchestrator handles the
clarifying-question path (dict return) but is not needed for the transfer path
(Command return).

Source: https://docs.langchain.com/oss/python/langgraph/graph-api
  "Command only adds dynamic edges—static edges defined with add_edge still
   execute. For each node, use either Command or static edges to route to the
   next nodes, not both."

LangSmith automatic tracing
============================
LangGraph automatically traces every node execution to LangSmith when
LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set in the environment. No
instrumentation code is required in this file. Every run_session() call creates
a new trace in LangSmith, with the session_id as the thread identifier making
all turns of a single conversation traceable as a group.

Running with LangSmith Studio (local development)
==================================================
Prerequisites: ANTHROPIC_API_KEY, LANGSMITH_API_KEY set in music_store_bot/.env

  pip install "langgraph-cli[inmem]"
  cd music_store_bot
  langgraph dev

Open LangSmith Studio at:
  https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024

Studio modes:
  Graph mode — visualise the compiled node/edge topology
  Chat mode  — interact with the bot directly; each turn is a live LangSmith trace
  Trace panel — inspect every node execution, tool call, and HITL interrupt

The development server supports hot-reloading: edit a prompt or node function
and Studio reflects the change without restarting.

Running the CLI directly (without Studio)
==========================================
  cd music_store_bot
  python main.py

Running the end-to-end demo script
===================================
  cd music_store_bot
  python demo.py
"""

import sqlite3
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

import config
from agents.catalog import catalog_agent_node
from agents.escalation import escalation_agent_node
from agents.recommendations import recommendations_agent_node
from agents.transaction import transaction_agent_node
from database import initialise_database
from nodes.guardrails_input import (
    input_guardrails_node,
    reject_node,
)
from nodes.guardrails_output import output_guardrails_node
from nodes.orchestrator import orchestrator_node, route_from_orchestrator
from state import BotState, get_initial_state

# ── Graph Assembly ─────────────────────────────────────────────────────────────

def build_graph(checkpointer=None) -> StateGraph:
    """Construct and compile the Music Store Bot StateGraph.

    Checkpointer strategy:
      No checkpointer (default): used when running under the LangGraph Agent
        Server (langgraph dev / LangSmith Studio). The platform injects its own
        managed checkpointer automatically — passing a custom one raises an error.
      SqliteSaver: used when running locally via python main.py or demo.py.
        Pass an explicit SqliteSaver instance for HITL support (interrupt/resume).
      InMemorySaver: used in tests to avoid touching disk.

    Args:
        checkpointer: Checkpointer instance, or None for the platform-managed default.

    Returns:
        A compiled CompiledStateGraph (Pregel instance) ready for invocation.
    """
    builder = StateGraph(BotState)

    # ── Nodes ──────────────────────────────────────────────────────────────────

    # Safety layer: inspect every user message for toxicity and off-topic content
    # before any LLM is invoked. A keyword blocklist provides sub-ms coverage;
    # an LLM fallback handles edge cases. Rejected messages never reach the
    # orchestrator — zero tokens from expensive models are consumed.
    builder.add_node("input_guardrails", input_guardrails_node)

    # Refusal node: returns a canned professional response when input guardrails
    # fire. No LLM call — this is a static message that cannot be prompt-injected.
    builder.add_node("reject_node", reject_node)

    # Routing node: classifies the customer's intent and transfers to the
    # appropriate specialist via a transfer tool. Has no SQL tools — routing only.
    builder.add_node("orchestrator", orchestrator_node)

    # Specialist: order history, invoices, spending totals. Two HITL moments:
    # pre-query confirmation and post-results feedback for LangSmith eval dataset.
    # Node name "transaction" must match the goto= value in transfer_to_transaction_agent.
    builder.add_node("transaction", transaction_agent_node)

    # Specialist: music recommendations based on purchase history or stated
    # preferences. Reads last_results from state to chain on transaction context
    # without re-querying the database.
    # Node name "recommendations" must match goto= in transfer_to_recommendations_agent.
    builder.add_node("recommendations", recommendations_agent_node)

    # Specialist: catalog search — tracks, albums, artists, genres. No HITL;
    # catalog lookups are read-only and low-risk. Can trigger escalation when an
    # item is not in the catalog.
    # Node name "catalog" must match goto= in transfer_to_catalog_agent.
    builder.add_node("catalog", catalog_agent_node)

    # Specialist: human escalation. Gathers context, auto-populates a support
    # form, and waits for HITL confirmation before "submitting" the ticket.
    # Node name "escalation" must match goto= in transfer_to_escalation_agent.
    builder.add_node("escalation", escalation_agent_node)

    # Output safety layer: checks every agent response for PII leakage and
    # hallucination before delivery to the customer. Runs deterministically after
    # every agent node — not a prompt instruction, which LLMs can ignore.
    builder.add_node("output_guardrails", output_guardrails_node)

    # ── Entry point ────────────────────────────────────────────────────────────

    # Every user message enters through input guardrails. No message ever reaches
    # the orchestrator or any agent without passing this check first.
    builder.set_entry_point("input_guardrails")

    # ── Edges ──────────────────────────────────────────────────────────────────

    # input_guardrails_node is annotated Command[Literal["reject_node","orchestrator"]].
    # LangGraph registers those edges for graph rendering from the type annotation —
    # adding add_conditional_edges() here creates duplicate entries with different
    # label types (str vs None) that cause a TypeError in draw_graph's sorted() call.
    # Runtime routing is handled entirely by the Command the node returns.

    # Rejected messages always end the graph — no further processing, no LLM.
    builder.add_edge("reject_node", END)

    # After orchestrator: route to the appropriate specialist agent.
    # route_from_orchestrator only fires when orchestrator_node returns a dict
    # (clarifying question path). When the orchestrator calls a transfer tool,
    # the resulting Command routes directly to the target specialist — this
    # conditional edge is bypassed.
    # route_from_orchestrator returns "transaction_agent" / "recommendations_agent" etc.
    # The mapping dict translates those return values to the actual registered node names
    # ("transaction", "recommendations", ...) which must match the goto= values in the
    # transfer tools. Using the mapping here avoids editing orchestrator.py.
    builder.add_conditional_edges(
        "orchestrator",
        route_from_orchestrator,
        {
            "transaction_agent": "transaction",
            "recommendations_agent": "recommendations",
            "catalog_agent": "catalog",
            "escalation_agent": "escalation",
            END: END,
        },
    )

    # Every specialist feeds directly into output guardrails after completing its
    # response. These are static edges: they fire whether the agent returns a dict
    # (normal response) OR a Command (agent handoff). When a handoff fires,
    # output_guardrails runs as a no-op because the last message is a ToolMessage
    # rather than an AIMessage. See module docstring for full explanation.
    for agent_node in ("transaction", "recommendations", "catalog", "escalation"):
        builder.add_edge(agent_node, "output_guardrails")

    # output_guardrails_node is annotated Command[Literal[END]].
    # LangGraph registers the END edge from the type annotation — adding add_edge()
    # here again creates the same mixed-label conflict in draw_graph. Omit it.

    return builder.compile(checkpointer=checkpointer)


# Compile once at import time — WITHOUT a checkpointer.
# The LangGraph Agent Server (langgraph dev / LangSmith Studio) injects its own
# managed checkpointer; passing a custom one raises a ValueError at startup.
# For local CLI / demo.py runs that need HITL, build_graph() is called again
# inside main() / demo.py with an explicit SqliteSaver.
app = build_graph()


# ── HITL Resume Helpers ────────────────────────────────────────────────────────

_CONFIRM_WORDS = frozenset({
    "yes", "confirm", "ok", "okay", "submit", "correct", "looks good",
    "good", "approve", "send", "go ahead", "proceed", "that's correct",
    "looks correct", "submit it", "send it",
})


def _get_pending_interrupt(state_snapshot):
    """Return the first interrupt value from a graph state snapshot, or None."""
    if not (state_snapshot and state_snapshot.tasks):
        return None
    for task in state_snapshot.tasks:
        for intr in task.interrupts:
            return intr.value
    return None


def _interrupt_display(interrupt_value) -> str:
    """Return a human-readable string from any interrupt value.

    For middleware interrupts the description is embedded in the first
    action_request. For legacy direct interrupt() calls the value IS the string.
    """
    if isinstance(interrupt_value, dict) and "action_requests" in interrupt_value:
        requests = interrupt_value.get("action_requests", [])
        if requests:
            return requests[0].get("description", "Awaiting your response.")
    return str(interrupt_value)


def _make_resume_command(user_message: str, interrupt_value) -> Command:
    """Build the Command(resume=...) payload for the correct interrupt type.

    All middleware interrupts now use approve / reject:
      - Confirmation words → approve (tool body runs, agent gets a positive ToolMessage).
      - Anything else     → reject with the user's message as feedback (tool is
                            skipped, message is added to conversation for the agent).
    Legacy direct interrupt() (no longer used after middleware migration) falls
    back to the plain Command(resume=user_message) format.
    """
    if not (isinstance(interrupt_value, dict) and "action_requests" in interrupt_value):
        # Legacy direct interrupt() — resume with raw string.
        return Command(resume=user_message)

    if any(w in user_message.lower() for w in _CONFIRM_WORDS):
        return Command(resume={"decisions": [{"type": "approve"}]})
    return Command(resume={"decisions": [{"type": "reject", "message": user_message}]})


# ── Session Helper ─────────────────────────────────────────────────────────────

def run_session(
    user_message: str,
    session_id: Optional[str] = None,
    graph=None,
) -> dict:
    """Invoke the bot with a user message and return the response.

    Handles two distinct invocation patterns automatically:

    Two resume modes are handled automatically:

    Normal turn: passes {"messages": [HumanMessage(...)]} — routes from the entry
      point (input_guardrails).

    HITL resume (middleware): HumanInTheLoopMiddleware fires a structured interrupt
      whose value is a dict with "action_requests" / "review_configs" keys. The
      resume format is Command(resume={"decisions": [...]}).

      - "respond" tools (confirm_search_parameters, collect_results_feedback):
        the user's message becomes the ToolMessage result directly.
      - "approve"/"reject" tools (review_and_submit_form): if the message looks
        like a confirmation → approve (tool runs); otherwise → reject with feedback.

    Source: https://docs.langchain.com/oss/python/langchain/human-in-the-loop

    Args:
        user_message: The customer's message for this turn.
        session_id: Session ID from a previous turn. None starts a new session.
        graph: Optional compiled graph override for tests.

    Returns:
        dict with:
          "session_id" (str) — carry across turns to continue the session
          "messages"   (list) — conversation history; when a HITL interrupt is
                                pending, the interrupt description is appended
                                as a synthetic AIMessage so the caller always
                                has the question to show the user
    """
    target_graph = graph or app
    thread_config = {"configurable": {"thread_id": session_id or ""}}

    if session_id is None:
        initial = get_initial_state()
        session_id = initial["session_id"]
        thread_config = {"configurable": {"thread_id": session_id}}
        invoke_input = dict(initial)
        invoke_input["messages"] = [HumanMessage(content=user_message)]
    else:
        thread_config = {"configurable": {"thread_id": session_id}}
        prior_state = target_graph.get_state(thread_config)

        prior_interrupt = _get_pending_interrupt(prior_state)
        if prior_interrupt is not None:
            invoke_input = _make_resume_command(user_message, prior_interrupt)
        else:
            invoke_input = {"messages": [HumanMessage(content=user_message)]}

    result = target_graph.invoke(invoke_input, config=thread_config)

    # After invocation, surface any NEW interrupt as a synthetic AIMessage so the
    # caller always sees the question as the last message in the list.
    post_state = target_graph.get_state(thread_config)
    new_interrupt = _get_pending_interrupt(post_state)

    messages = result["messages"]
    if new_interrupt is not None:
        messages = messages + [AIMessage(content=_interrupt_display(new_interrupt))]

    return {"session_id": session_id, "messages": messages}


# ── CLI Entry Point ────────────────────────────────────────────────────────────

def main() -> None:
    """Run the Music Store Bot in interactive CLI mode.

    Usage:
        cd music_store_bot
        python main.py

    Type a message and press Enter. Type 'quit' or 'exit' to stop.
    Each session gets a unique session_id used as the LangGraph thread_id —
    all turns of the session are grouped under that thread_id in LangSmith.
    """
    initialise_database()

    # Build a local graph with SqliteSaver for HITL support (interrupt/resume).
    # This is separate from the module-level `app` which has no checkpointer
    # (required for langgraph dev / LangSmith Studio compatibility).
    local_app = build_graph(
        checkpointer=SqliteSaver(
            sqlite3.connect(config.CHECKPOINT_DB_PATH, check_same_thread=False)
        )
    )

    print("Music Store Bot — type your message, or 'quit' to exit.")
    print("(Set LANGSMITH_TRACING=true to see traces at smith.langchain.com)")
    print("-" * 60)

    session_id = None

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if not user_input:
            continue

        result = run_session(user_input, session_id=session_id, graph=local_app)
        session_id = result["session_id"]

        last_message = result["messages"][-1]
        print(f"Bot: {last_message.content}")
        print()


if __name__ == "__main__":
    main()
