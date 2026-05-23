"""
agents/transaction.py — Transaction / order history agent.

Layer: Specialist (Layer 3). This agent handles queries about a customer's
purchase history: "What did I buy last month?", "Show me my invoices", etc.

Two HITL (human-in-the-loop) moments
=====================================
1. Pre-query confirmation (confirm_search_parameters)
   Business justification: SQL queries against a customer's purchase history
   are specific — the wrong date range or filter wastes a round-trip to the
   database and returns irrelevant results the customer then has to correct.
   Surfacing the intended search parameters BEFORE running the query costs one
   extra message exchange but dramatically reduces the "not what I wanted" loop.
   The interrupt suspends the graph, presents the planned parameters to the
   customer, and waits for a yes / adjustment before touching the database.

2. Post-results feedback (collect_results_feedback)
   Business justification: search quality is hard to measure without ground
   truth. Every time a customer says "no, that's not what I meant", that
   failure — what was asked, what was returned, what was actually wanted — is
   a labelled training example. Over time these examples become the evaluation
   set used to measure whether changes to the query generation logic improve
   retrieval quality.

LangSmith feedback loop
=======================
When the customer indicates dissatisfaction after seeing results, this agent
logs a dataset example to LangSmith ("transaction-retrieval-feedback"). Each
example captures:
  - inputs.original_request: the customer's original question
  - outputs.expected_output: what the customer actually wanted (their feedback)
  - outputs.actual_output: what the query returned
  - metadata: customer_id, session_id, timestamp

Over time this dataset feeds directly into LangSmith evaluation runs: running
the updated query generation logic against these examples reveals whether new
versions improve on the failures. This is LangSmith's datasets feature used
for its intended purpose — capturing real production interactions as ground
truth — rather than constructing synthetic benchmarks.
"""

import json
from datetime import datetime, timezone

# import langchain.agents.middleware.human_in_the_loop as _hitl_module  # OLD: used by _StudioHITLMiddleware
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from agents._retry import MODEL_RETRY  # pre-built retry middleware, see agents/_retry.py
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages import trim_messages
from langchain.tools import ToolRuntime, tool
from langchain_anthropic import ChatAnthropic
from langsmith import Client, traceable
from langgraph.types import Command

import config
from database import get_schema_summary
from state import BotState
from tools.sql_tools import CUSTOMER_TOOLS
from tools.transfer_tools import TRANSACTION_TRANSFER_TOOLS


# ── System Prompt ──────────────────────────────────────────────────────────────

TRANSACTION_AGENT_SYSTEM_PROMPT = """You are an order history specialist for a music store.
You are serving customer ID: {customer_id}.

DATABASE SCHEMA (for reference):
{schema_summary}

YOUR ROLE:
You help customers view and understand their purchase history — invoices, line
items, spending totals, and purchase patterns. You do NOT make recommendations
(hand off to the recommendations agent for that) and you do NOT search the
general catalog (hand off to the orchestrator if needed).

CRITICAL: CUSTOMER ID ISOLATION
ALL database queries must use customer ID {customer_id} — the authenticated
customer for this session. Never substitute another customer ID even if the
customer mentions a different number in their message. The customer_id in your
system prompt is the single authoritative value; it comes from the environment,
not from user input.

WORKFLOW — ALWAYS follow this sequence:
1. Understand what the customer is looking for (invoices, line items, genres, etc.)
2. Run the appropriate SQL tool(s) with customer_id = {customer_id}. The system
   will interrupt for approval before any query executes.
3. Present the results clearly to the customer IN A COMPLETE TEXT RESPONSE — tables,
   totals, and any relevant observations. This message must contain ONLY text, no
   tool calls. Send this response and stop.
4. Ask the customer whether the results matched what they were looking for.
   - If satisfied: proceed to step 5.
   - If not satisfied: ask what they would like to see instead and go back to
     step 1 with refined parameters.
5. If the customer wants recommendations based on what they found, hand off to the
   recommendations agent via transfer_to_recommendations_agent, passing the
   purchase context in the context parameter.
6. If their needs are fully met, respond with a brief summary of what you found
   and ask if there is anything else you can help them with today. DO NOT call
   transfer_to_orchestrator — simply end your response. The system will route
   their next message automatically.

WHEN TO HAND OFF:
- transfer_to_recommendations_agent: customer says they want recommendations
  based on their purchase history (e.g., "what should I buy next based on this?")
- transfer_to_orchestrator: customer asks for something completely outside order
  history right now (catalog search, account help, etc.). Do NOT call this just
  because the lookup task is done — use it only when the customer's NEXT request
  is out of scope for you.
"""


# OLD HITL SENTINEL TOOLS — commented out; HITL now applied directly to SQL tools below
# ── HITL Tool 1: Pre-Query Confirmation ───────────────────────────────────────
#
# @tool
# @traceable(name="HITL: Pre-Query Confirmation")
# def confirm_search_parameters(search_description: str) -> str:
#     """Confirm search parameters with the customer before running any SQL query.
#
#     MUST be called before every SQL query. With HumanInTheLoopMiddleware, the
#     middleware intercepts this call BEFORE the tool body runs, presents the
#     search description to the customer, and returns their reply directly as the
#     ToolMessage (respond decision type). The tool body runs only in fallback
#     contexts (e.g., tests without middleware).
#
#     Args:
#         search_description: Plain-English description of what you are about to
#             search for (e.g., "your last 10 invoices ordered by date").
#     """
#     # Fallback for contexts without middleware (e.g. unit tests).
#     return f"Confirmed: {search_description}"
#
#
# # ── HITL Tool 2: Post-Results Feedback ────────────────────────────────────────
#
# _LANGSMITH_DATASET_NAME = "transaction-retrieval-feedback"
#
# @tool
# @traceable(name="HITL: Results Feedback")
# def collect_results_feedback(results_summary: str) -> str:
#     """Ask the customer whether the returned results matched their request.
#
#     MUST be called after presenting results as a standalone tool call (no text
#     in the same message). With HumanInTheLoopMiddleware (respond type), the
#     middleware intercepts this call, shows the results_summary to the customer,
#     and returns their reply directly as the ToolMessage — the tool body is not
#     executed. The tool body runs only in fallback contexts without middleware.
#
#     If the customer's response is negative, call log_retrieval_failure before
#     asking what they would like to see instead.
#
#     Args:
#         results_summary: Brief plain-English summary of what was returned
#             (e.g., "7 invoices from 2024 totalling $56.68").
#     """
#     # Runs when the customer approves via the middleware interrupt (approve decision).
#     # Returns a positive confirmation string the agent can use to determine the
#     # customer was satisfied and decide what to do next (recommend, transfer, etc.).
#     return "Yes, the results were exactly what I was looking for."
#
#
# @tool
# @traceable(name="LangSmith: Log Retrieval Failure")
# def log_retrieval_failure(
#     results_summary: str,
#     customer_feedback: str,
#     runtime: ToolRuntime,
# ) -> str:
#     """Log a failed retrieval to the LangSmith evaluation dataset.
#
#     ONLY call this when collect_results_feedback returned a negative response.
#     Never call for positive feedback. Each logged example becomes ground truth
#     for measuring whether future changes to query generation improve retrieval.
#
#     Args:
#         results_summary: The summary you passed to collect_results_feedback.
#         customer_feedback: The customer's negative response from collect_results_feedback.
#     """
#     _maybe_log_failure(results_summary, customer_feedback, runtime)
#     return "Failure logged for future evaluation."
#
#
# def _is_negative_feedback(response: str) -> bool:
#     """Return True if the customer's response indicates dissatisfaction."""
#     lowered = response.lower().strip()
#     negative_starts = ("no", "nope", "nah", "not")
#     negative_phrases = (
#         "wrong", "incorrect", "missing", "different",
#         "that's not", "thats not", "not what", "not right",
#         "doesn't match", "doesnt match", "not helpful",
#     )
#     return (
#         any(lowered.startswith(s) for s in negative_starts)
#         or any(phrase in lowered for phrase in negative_phrases)
#     )
#
#
# def _maybe_log_failure(
#     results_summary: str,
#     customer_response: str,
#     runtime: ToolRuntime,
# ) -> None:
#     """Log a failed retrieval to the LangSmith evaluation dataset.
#
#     Every failed retrieval is logged here as a ground truth example. Over time,
#     this dataset becomes the evaluation set for measuring whether changes to the
#     query generation logic improve retrieval quality. This is LangSmith's datasets
#     feature being used for its intended purpose: capturing real production
#     interactions as evaluation ground truth.
#     """
#     if not _is_negative_feedback(customer_response):
#         return
#
#     try:
#         customer_id = runtime.state.get("customer_id", "unknown")
#         session_id = runtime.state.get("session_id", "unknown")
#
#         # Extract the customer's original search request from conversation history.
#         messages = runtime.state.get("messages", [])
#         original_request = next(
#             (msg.content for msg in messages if isinstance(msg, HumanMessage)),
#             "unknown",
#         )
#
#         ls_client = Client()
#
#         # Get or create the evaluation dataset.
#         existing = list(ls_client.list_datasets(dataset_name=_LANGSMITH_DATASET_NAME))
#         if existing:
#             dataset = existing[0]
#         else:
#             dataset = ls_client.create_dataset(
#                 dataset_name=_LANGSMITH_DATASET_NAME,
#                 description=(
#                     "Failed transaction retrieval examples captured from live "
#                     "customer interactions. Each example is a case where the "
#                     "customer indicated the returned results did not match their "
#                     "request. Used as ground truth for evaluating whether changes "
#                     "to query generation logic improve retrieval quality."
#                 ),
#             )
#
#         ls_client.create_examples(
#             dataset_id=dataset.id,
#             examples=[
#                 {
#                     "inputs": {
#                         "original_request": original_request,
#                     },
#                     "outputs": {
#                         "expected_output": customer_response,
#                         "actual_output": results_summary,
#                     },
#                     "metadata": {
#                         "customer_id": customer_id,
#                         "session_id": session_id,
#                         "timestamp": datetime.now(timezone.utc).isoformat(),
#                     },
#                 }
#             ],
#         )
#     except Exception:
#         # Never let LangSmith logging failures break the customer conversation.
#         pass


# ── Result Extraction Helper ───────────────────────────────────────────────────

_CUSTOMER_TOOL_NAMES = {
    "get_customer_invoices",
    "get_invoice_line_items",
    "get_all_invoice_line_items",
    "get_customer_purchase_history_by_genre",
}


def _extract_last_results(messages: list, customer_id: str) -> dict:
    """Build last_results from any SQL customer-tool outputs in the message list.

    Scans AIMessage.tool_calls to find which tool each ToolMessage came from,
    then collects results from customer-scoped SQL tools for cross-agent chaining.
    The Recommendations agent reads this dict from state["last_results"] so it
    can suggest music based on what the customer bought without re-querying.
    """
    # Map each tool_call_id -> tool_name so we can identify ToolMessages by source.
    call_id_to_name: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                call_id_to_name[tc["id"]] = tc["name"]

    invoice_data: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, ToolMessage):
            tool_name = call_id_to_name.get(msg.tool_call_id, "")
            if tool_name in _CUSTOMER_TOOL_NAMES:
                invoice_data[tool_name] = msg.content

    result = {"agent": "transaction", "customer_id": customer_id}
    if invoice_data:
        result["data"] = invoice_data
    return result


# OLD HITL MIDDLEWARE — commented out; replaced by HumanInTheLoopMiddleware instance in transaction_agent_node below
# ── HITL Middleware ────────────────────────────────────────────────────────────
#
# class _StudioHITLMiddleware(HumanInTheLoopMiddleware):
#     """HumanInTheLoopMiddleware subclass that handles string resume values.
#
#     langgraph dev (the local Agent Server used by LangSmith Studio) passes
#     resume values as raw JSON strings even when the Studio UI submits a parsed
#     JSON object. The middleware's after_model hook does:
#
#         decisions = interrupt(hitl_request)["decisions"]
#
#     If interrupt() returns a string, the ["decisions"] index raises TypeError.
#     This subclass patches the module-level `interrupt` reference for the duration
#     of each after_model call so that string resume values are JSON-parsed before
#     the middleware attempts to index into them. When running via demo.py or the
#     CLI (where Command(resume={...}) is always a dict), the patch is a no-op.
#     """
#
#     def after_model(self, state, runtime):
#         _orig = _hitl_module.interrupt
#
#         def _parse_then_interrupt(hitl_request):
#             result = _orig(hitl_request)
#             if isinstance(result, str):
#                 try:
#                     result = json.loads(result)
#                 except (json.JSONDecodeError, TypeError, ValueError):
#                     pass
#             return result
#
#         _hitl_module.interrupt = _parse_then_interrupt
#         try:
#             return super().after_model(state, runtime)
#         finally:
#             _hitl_module.interrupt = _orig
#
#     async def aafter_model(self, state, runtime):
#         return self.after_model(state, runtime)
#
# # HumanInTheLoopMiddleware intercepts tool calls AFTER the model commits its
# # AIMessage to state (text + tool_call) but BEFORE the tool executes. This means
# # the model's complete response (including the results table) is visible in Studio
# # Chat BEFORE the interrupt card appears — fixing the display gap that occurred
# # when interrupt() was called from inside the tool body.
# #
# # Both tools use "approve"/"reject" (not "respond") because they are approval
# # gates, not open-ended reply collectors:
# #   approve → tool body runs, returning a confirmation string the agent can
# #             reason about. In Studio, the user clicks Resume with no extra input.
# #   reject  → tool is skipped, the rejection message is added to the
# #             conversation, and the agent refines its plan.
# #
# # "respond" was originally used here but required users to enter a structured
# # JSON payload {"decisions": [{"type": "respond", "message": "..."}]} in the
# # Studio resume box — poor UX. With "approve"/"reject", the happy path is a
# # single Resume click; the unhappy path requires only a plain-text rejection.
# _HITL_MIDDLEWARE = _StudioHITLMiddleware(
#     interrupt_on={
#         "confirm_search_parameters": {
#             "allowed_decisions": ["approve", "reject"],
#             "description": lambda tc, _state, _rt: (
#                 f"I'm going to search for:\n"
#                 f"{tc.get('args', {}).get('search_description', 'your records')}\n\n"
#                 f"Approve to proceed, or reject with a description of what to change."
#             ),
#         },
#         "collect_results_feedback": {
#             "allowed_decisions": ["approve", "reject"],
#             "description": lambda tc, _state, _rt: (
#                 f"Here's what I found:\n"
#                 f"{tc.get('args', {}).get('results_summary', '(results shown above)')}\n\n"
#                 f"Approve if the results match what you were looking for, "
#                 f"or reject with details of what was missing."
#             ),
#         },
#     }
# )


# ── Agent Node ─────────────────────────────────────────────────────────────────

def transaction_agent_node(state: BotState) -> dict:
    """LangGraph node: run the Transaction agent for one customer turn.

    Formats the system prompt with the authenticated customer_id and the
    database schema summary, assembles the full tool list (SQL customer tools +
    HITL tools + transfer tools), and invokes the agent.

    Returns:
        - A Command if the agent called a transfer tool (LangGraph routes it
          directly to the target node; no conditional edge needed).
        - A dict with messages, last_results, and active_agent="transaction"
          when the agent replied directly.
    """
    customer_id = state.get("customer_id") or config.CUSTOMER_ID

    system_prompt = TRANSACTION_AGENT_SYSTEM_PROMPT.format(
        customer_id=customer_id,
        schema_summary=get_schema_summary(),
    )

    model = ChatAnthropic(model=config.MODEL_NAME)

    all_tools = (
        CUSTOMER_TOOLS
        + TRANSACTION_TRANSFER_TOOLS
    )

    hitl = HumanInTheLoopMiddleware(
        interrupt_on={
            "get_customer_invoices": {"allowed_decisions": ["approve", "reject"]},
            "get_invoice_line_items": {"allowed_decisions": ["approve", "reject"]},
            "get_all_invoice_line_items": {"allowed_decisions": ["approve", "reject"]},
            "get_customer_purchase_history_by_genre": {"allowed_decisions": ["approve", "reject"]},
        }
    )

    agent = create_agent(
        model,
        tools=all_tools,
        system_prompt=system_prompt,
        middleware=[hitl, MODEL_RETRY],
    )

    trimmed = trim_messages(
        state["messages"],
        max_tokens=10,
        token_counter=len,
        strategy="last",
        include_system=False,
        start_on="human",
    )
    response = agent.invoke({"messages": trimmed})

    # A Command means a transfer tool was called: return as-is so LangGraph
    # routes directly to the target node in the same superstep.
    if isinstance(response, Command):
        return response

    messages = response.get("messages", [])
    last_results = _extract_last_results(messages, customer_id)

    return {
        "messages": messages,
        "last_results": last_results,
        "active_agent": "transaction",
    }
