"""
agents/escalation.py — Human escalation agent with HITL form review.

Layer: Specialist (Layer 3). This agent handles requests the bot cannot fulfil —
items not in the catalog, complex issues requiring human judgment, or customers
who explicitly ask for a human. Its job is to gather context from the session,
auto-populate a support form, and verify it with the customer before "submitting."

Simulated form submission: The form submission in this implementation is simulated
for demo purposes — no real CRM integration is made. The agent returns a fictional
ticket number and response time estimate. In production, the review_and_submit_form
tool would call a real CRM API (Zendesk, Salesforce Service Cloud, etc.) using the
same form data, and return the real ticket ID. The agent architecture is unchanged
— only the tool implementation differs. The graph, the HITL interrupt, the form
structure, and the system prompt all remain identical in production.

HITL before submission is trust-building, not just friction: the customer sees
exactly what will be sent on their behalf before it is sent. This matters most when
the customer is already frustrated (they reached Escalation because the bot could
not help them). Showing the form and asking for confirmation turns the submission
from something that happens *to* the customer into something they control. In
LangSmith Studio, the interrupt will appear as a named pause in the trace — the
customer's review and confirmation are visible as distinct events. This also gives
support agents reading the transcript a clear signal that the customer approved the
ticket content.
"""

import json
import random

# import langchain.agents.middleware.human_in_the_loop as _hitl_module  # OLD: used by _StudioHITLMiddleware
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from agents._retry import MODEL_RETRY
from langchain.messages import AIMessage
from langchain_core.messages import trim_messages
from langchain.tools import ToolRuntime, tool
from langchain_anthropic import ChatAnthropic
from langsmith import traceable
from langgraph.types import Command


# OLD HITL: _StudioHITLMiddleware — commented out; using plain HumanInTheLoopMiddleware below
# class _StudioHITLMiddleware(HumanInTheLoopMiddleware):
#     """Handles string resume values from langgraph dev / Studio — see transaction.py."""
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

import config
from state import BotState
from tools.transfer_tools import ESCALATION_TRANSFER_TOOLS


# ── System Prompt ──────────────────────────────────────────────────────────────

ESCALATION_AGENT_SYSTEM_PROMPT = """You are a customer escalation specialist for a music store.
You are serving customer ID: {customer_id}.

The customer needs help that the automated system could not provide.
Their unresolved request: {unresolved_request}

YOUR ROLE:
You gather the context needed for a human support agent to help this customer,
build a support form pre-populated with what you know, present it to the customer
for review, and submit it once they confirm. You do not resolve the underlying
issue yourself — your job is to ensure the customer's request reaches a human agent
with full context and the customer's explicit approval.

WORKFLOW — ALWAYS follow this sequence exactly:
1. Call build_support_form with an appropriate request_type and the customer's
   unresolved_request as the customer_request. Use the notes parameter to add any
   relevant context from the conversation (e.g., what the bot tried, what was not
   found).
2. ALWAYS call review_and_submit_form with the form content from step 1.
   The customer will see the form and approve or reject it. NEVER submit without
   showing the form first — the customer must approve what will be sent.
3. If the customer approves: the tool runs and returns a ticket number and response
   time. Share these with the customer.
   If the customer rejects with changes: rebuild the form using build_support_form
   with the updated details and call review_and_submit_form again.
4. Confirm that the ticket has been created, thank the customer for their patience,
   and let them know someone will be in touch within 24 hours.
5. Hand back to the orchestrator via transfer_to_orchestrator once the submission
   is complete.

REQUEST TYPES to use:
- "catalog_not_found": item the customer asked for is not in the catalog
- "human_requested": customer explicitly asked to speak to a human
- "refund_dispute": customer has a billing or refund issue
- "account_issue": account-level problem that the bot cannot resolve
- "general_inquiry": anything that does not fit the above categories
"""


# ── Tool 1: Support Form Builder ───────────────────────────────────────────────

@tool
@traceable(name="Escalation: Build Support Form")
def build_support_form(
    request_type: str,
    customer_request: str,
    notes: str = "",
    runtime: ToolRuntime = None,
) -> str:
    """Build a formatted support request form ready to show the customer for review.

    Combines the provided parameters with session context (customer_id, session_id)
    from state to produce a complete, human-readable support ticket draft.

    Args:
        request_type: Category of the request (e.g., "catalog_not_found",
            "human_requested", "refund_dispute").
        customer_request: The customer's original request in plain English —
            what they asked for that the bot could not fulfil.
        notes: Optional additional context for the support agent (e.g., what
            the bot already tried, search terms that returned no results).
    """
    customer_id = runtime.state.get("customer_id", "unknown") if runtime else "unknown"
    session_id = runtime.state.get("session_id", "unknown") if runtime else "unknown"

    lines = [
        "=== SUPPORT REQUEST FORM ===",
        f"Customer ID:    {customer_id}",
        f"Session ID:     {session_id}",
        f"Request Type:   {request_type}",
        f"Description:    {customer_request}",
    ]
    if notes:
        lines.append(f"Notes:          {notes}")
    lines.append("============================")

    return "\n".join(lines)


# ── Tool 2: HITL Form Review and Submit ───────────────────────────────────────

@tool
@traceable(name="HITL: Escalation Form Review")
def review_and_submit_form(form_content: str) -> str:
    """Show the support form to the customer for review, then submit it.

    With HumanInTheLoopMiddleware (approve/reject type): the middleware intercepts
    this call and shows the form_content to the customer for approval. If they
    approve, this tool body runs and submits the form. If they reject with feedback,
    the tool is skipped and the agent receives the rejection message to rebuild
    the form and try again.

    This is a trust-building interaction — the customer controls exactly what is
    sent on their behalf before it is submitted.

    Args:
        form_content: The formatted support form string built by build_support_form.
    """
    # This body runs only when the customer approves via the middleware interrupt.
    # Simulated submission for demo purposes. In production, this would call a CRM
    # API (Zendesk, Salesforce Service Cloud, etc.) and return the real ticket ID.
    ticket_num = f"TKT-{random.randint(1000, 9999)}"
    return (
        f"Support request submitted.\n"
        f"Ticket number: {ticket_num}\n"
        f"Estimated response time: within 24 hours"
    )


# ── Agent Node ─────────────────────────────────────────────────────────────────

def escalation_agent_node(state: BotState) -> dict:
    """LangGraph node: run the Escalation agent for one customer turn.

    Formats the system prompt with customer_id and unresolved_request from state,
    assembles the form-building and HITL tools plus transfer tools, and invokes
    the agent.

    Returns:
        - A Command if the agent called a transfer tool (LangGraph routes it
          directly to the target node; no conditional edge needed).
        - A dict with messages and active_agent="escalation" when the agent
          replied directly (including mid-loop HITL — the interrupt already
          suspended the graph).
    """
    customer_id = state.get("customer_id") or config.CUSTOMER_ID
    unresolved_request = state.get("unresolved_request", "")

    system_prompt = ESCALATION_AGENT_SYSTEM_PROMPT.format(
        customer_id=customer_id,
        unresolved_request=unresolved_request or "(not specified — customer initiated escalation directly)",
    )

    model = ChatAnthropic(model=config.MODEL_NAME)

    all_tools = (
        [build_support_form, review_and_submit_form]
        + ESCALATION_TRANSFER_TOOLS
    )

    # HumanInTheLoopMiddleware intercepts review_and_submit_form BEFORE it runs.
    # The customer sees the full form in the interrupt card and chooses:
    #   approve → tool body executes → form submitted → ticket number returned
    #   reject  → tool skipped → rejection message added to conversation →
    #              agent rebuilds form and calls review_and_submit_form again
    hitl = HumanInTheLoopMiddleware(
        interrupt_on={
            "review_and_submit_form": {
                "allowed_decisions": ["approve", "reject"],
                "description": lambda tc, _state, _rt: (
                    f"Please review your support request. "
                    f"Approve to submit, or reject to make changes:\n\n"
                    f"{tc.get('args', {}).get('form_content', '')}"
                ),
            }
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

    return {
        "messages": messages,
        "active_agent": "escalation",
    }
