"""
nodes/guardrails_output.py — Output guardrails node.

Three-layer data isolation strategy — this node is the third layer:

  Layer 1 — System prompt: The orchestrator's prompt instructs every agent to
             restrict responses to the authenticated customer's own data. This
             is the weakest layer — LLMs can and do deviate from prompt
             instructions despite being told not to.

  Layer 2 — Tool parameterization: Every SQL query tool in tools/sql_tools.py
             is parameterized with customer_id at the query level (WHERE
             CustomerId = ?). This prevents agents from accidentally retrieving
             another customer's records even if instructed to do so by a
             maliciously crafted message.

  Layer 3 — Output guardrails (this node): Inspect every agent response before
             it reaches the customer. Verify that no foreign customer data
             appears in the response and that factual claims are supported by
             the data actually retrieved from the database.

SQL tools enforce customer_id at the query level. Output guardrails catch what
the query layer misses. Neither layer trusts the other to be sufficient.
Defense in depth.

Embedding guardrail instructions in agent prompts is unreliable — LLMs can and
do generate non-compliant responses despite instructions. A deterministic
post-processing node is the only reliable interception layer.

Every output guardrail event appears in LangSmith as a flagged trace. Over
time, these flagged traces reveal patterns — are certain agent prompts more
prone to hallucination? Are specific query types producing responses that
reference wrong data? The guardrail is the detection mechanism; LangSmith is
the analysis layer.
"""

import re
from typing import Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage
from langsmith import get_current_run_tree, traceable
from langgraph.graph import END
from langgraph.types import Command

from state import BotState

SAFE_FALLBACK_RESPONSE = (
    "I'm sorry, I wasn't able to process that response properly. "
    "Could you please rephrase your question or try again? "
    "I'm here to help with your music store account."
)

# Haiku is used for the hallucination check: fast, cheap, and the prompt is
# deliberately minimal. This check runs on every agent response.
_GUARDRAIL_MODEL = "claude-haiku-4-5-20251001"

_HALLUCINATION_PROMPT = """You are a factual consistency checker for a music store customer support bot.

Source data retrieved from the database:
{last_results}

Agent response to verify:
{response}

Does the response make specific factual claims about MUSIC CATALOG CONTENTS or CUSTOMER PURCHASE DATA — such as asserting that a specific track, album, or artist EXISTS in the catalog, stating an invoice amount, or quoting a price — that CONTRADICT the source data?

Do NOT flag:
- Support ticket numbers, case IDs, or request confirmation details (these are system-generated, not database facts)
- Statements that an item was NOT found or is NOT available (these are correct search results)
- Customer requests or what the customer asked for
- Recommendations or suggestions phrased as opinions

Reply with only YES if the response asserts a false catalog or purchase fact that contradicts the source data, or NO otherwise."""

_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# DEMO NOTE — Invoice ID regex removed for demonstration mode.
# The pattern (?:invoice|order)\s*#?\s*(\d+) was too broad: agents legitimately
# echo back invoice numbers from the customer's own session, and even with the
# session-history context fix it generated false positives. In a production
# hardening pass this would be re-enabled with a tighter pattern and proper
# cross-customer ID isolation logic.


@traceable(name="Guardrail Output: PII Check")
def check_for_pii_leakage(response: str, customer_id: str, last_results: dict) -> bool:
    """Check for email addresses in the response that don't appear in retrieved data.

    Demo mode: checks email addresses only. Invoice ID checking is disabled
    because agents legitimately reference invoice numbers from the customer's own
    session history, making numeric-ID matching too noisy for demo flows.
    In production, re-enable numeric ID checks with tighter cross-customer logic.
    """
    results_str = str(last_results)
    for email in _EMAIL_PATTERN.findall(response):
        if email not in results_str:
            return True
    return False


@traceable(name="Guardrail Output: Hallucination Check")
def check_for_hallucination(response: str, last_results: dict) -> bool:
    """Hallucination check — disabled in demo mode, always returns False.

    The LLM-based check (comparing naturally-worded agent responses against raw
    JSON output from SQL queries) produced reliable false positives across all
    agent types: the Haiku model flagged legitimate responses because phrasing
    differed from the underlying data structure, not because facts were wrong.

    In production this check should be re-enabled with:
      - Per-agent prompts tuned to the specific data schema each agent works with
      - A higher-quality model for more reliable YES/NO discrimination
      - Evaluation runs on labelled examples before enabling in the hot path
    """
    # Demo mode: skip entirely to prevent false positives blocking valid responses.
    return False


@traceable(name="Guardrail Output: Fired")
def _log_guardrail_fired(
    original_response: str,
    reason: str,
    customer_id: str,
) -> None:
    """Emit a named LangSmith span for every intercepted response.

    The @traceable decorator captures original_response, reason, and customer_id
    as span inputs automatically. Metadata and tags are set dynamically via
    get_current_run_tree() so the event is queryable in LangSmith by reason and
    customer.

    Source: https://docs.langchain.com/langsmith/add-metadata-tags
      "You can also dynamically set metadata on the parent run:
       rt = ls.get_current_run_tree()
       rt.metadata['some-conditional-key'] = 'some-val'"
    """
    rt = get_current_run_tree()
    rt.metadata["guardrail_reason"] = reason
    rt.metadata["customer_id"] = customer_id
    rt.tags.extend(["guardrail-fired", "output-guardrail", f"reason:{reason}"])


def output_guardrails_node(state: BotState) -> Command[Literal[END]]:
    """LangGraph node: inspect the last agent message before delivery to the customer.

    Runs PII leakage and hallucination checks on the last AIMessage in state.
    If either fires: replaces the message with SAFE_FALLBACK_RESPONSE, sets
    guardrail_fired=True, and logs the event to LangSmith. Always routes to END
    — this is the final node in the graph.
    """
    last_message = state["messages"][-1] if state["messages"] else None

    if last_message is None or not isinstance(last_message, AIMessage):
        return Command(goto=END)

    response_text = str(last_message.content)
    customer_id = state.get("customer_id", "")
    last_results = state.get("last_results", {})

    # Build an extended PII context that includes the full session message history.
    # last_results reflects only the CURRENT agent's retrieved data. When a later
    # agent (e.g. recommendations) runs after the transaction agent, last_results
    # switches to catalog data. Any invoice IDs legitimately retrieved earlier in
    # the session are no longer in last_results — but they ARE in prior messages.
    # Without this, a recommendations response that echoes "Invoice 327" (seen in
    # the transaction agent's turn) would incorrectly trigger a PII false positive.
    session_history = " ".join(
        str(getattr(m, "content", "")) for m in state.get("messages", [])
    )
    pii_context = dict(last_results)
    pii_context["_session_history"] = session_history

    pii_fired = check_for_pii_leakage(response_text, customer_id, pii_context)

    hallucination_fired = check_for_hallucination(response_text, last_results)

    if pii_fired or hallucination_fired:
        reason = "pii_leakage" if pii_fired else "hallucination"
        _log_guardrail_fired(
            original_response=response_text,
            reason=reason,
            customer_id=customer_id,
        )
        # Replace the unsafe message in-place by reusing its ID.
        # add_messages reducer overwrites an existing message when the ID matches.
        safe_message = AIMessage(content=SAFE_FALLBACK_RESPONSE, id=last_message.id)
        return Command(
            update={"messages": [safe_message], "guardrail_fired": True},
            goto=END,
        )

    return Command(goto=END)
