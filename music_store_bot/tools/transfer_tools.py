"""
tools/transfer_tools.py — Agent handoff / transfer tools for the Handoffs pattern.

In the Handoffs pattern, each agent exposes transfer tools that return LangGraph
Command objects. When an agent calls a transfer tool, LangGraph intercepts the
Command, routes execution DIRECTLY to the target agent node, and carries the full
BotState with it. The customer never sees this handoff — they continue talking to
the bot seamlessly.

Why Command objects instead of plain dicts?
    The previous implementation returned plain dicts like {"active_agent": "transaction"}.
    Those dicts update state but do NOT move execution — the graph still waits for a
    conditional edge to check active_agent on the *next* invocation. A Command with
    goto="<node_name>" performs the routing immediately, in the same superstep as the
    tool call. This is the canonical Handoffs pattern per official LangChain docs:
    https://docs.langchain.com/oss/python/langchain/multi-agent/handoffs

Why is Handoffs fundamentally different from Subagents?
    Subagents: the orchestrator calls a subagent as a tool, receives its result, and
    returns that result to the user. Control always flows back through the orchestrator.
    The orchestrator owns every conversation turn and synthesises all specialist output.

    Handoffs: a transfer tool moves ownership of the conversation DIRECTLY to the
    target agent. The target agent then speaks to the customer without routing back
    through the orchestrator. Control only returns to the orchestrator when the target
    agent explicitly calls transfer_to_orchestrator(). This allows multi-turn specialist
    conversations — e.g., the Transaction agent answering several follow-up questions
    about an invoice — without re-routing every single message through a coordinator.

Why include both AIMessage and ToolMessage in the state update?
    LangChain/LangGraph requires that every tool call in the conversation history is
    paired with a ToolMessage response. Without this pair, the receiving agent sees
    malformed history and may error or hallucinate. We include the AIMessage that
    triggered the handoff + a ToolMessage acknowledging it, so the receiving agent
    starts with a clean, valid message sequence.

    Source: https://docs.langchain.com/oss/python/langchain/multi-agent/handoffs
      "you must include both: The AIMessage containing the tool call (the message
       that triggered the handoff) and A ToolMessage acknowledging the handoff"
"""

from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langsmith import traceable
from langgraph.types import Command


@tool
@traceable(name="Handoff: Transfer to Orchestrator")
def transfer_to_orchestrator(reason: str, runtime: ToolRuntime) -> Command:
    """Return control to the orchestrator agent.

    Target agent: orchestrator node.
    State updates: active_agent → "orchestrator".
    Use when: this agent has completed its task, the customer's next request is
    outside this agent's domain, or the conversation needs re-routing to a
    different specialist. Any subagent can call this to yield the conversation
    back to the central coordinator.

    The reason parameter summarises why the transfer is happening — it appears in
    LangSmith traces and aids debugging of unexpected routing decisions.

    This transfer is traced so that LangSmith captures the routing decision — the
    reason parameter shows WHY the orchestrator or agent chose to hand off, which
    is critical for debugging unexpected routing behavior. The active_agent state
    update means LangSmith traces will show which agent owned each conversation phase.
    """
    last_ai_message = next(
        msg for msg in reversed(runtime.state["messages"]) if isinstance(msg, AIMessage)
    )
    transfer_message = ToolMessage(
        content=f"Transferred to orchestrator. Reason: {reason}",
        tool_call_id=runtime.tool_call_id,
    )
    return Command(
        goto="orchestrator",
        update={
            "active_agent": "orchestrator",
            "messages": [last_ai_message, transfer_message],
        },
        graph=Command.PARENT,
    )


@tool
@traceable(name="Handoff: Transfer to Transaction Agent")
def transfer_to_transaction_agent(reason: str, runtime: ToolRuntime) -> Command:
    """Transfer control to the Transaction agent.

    Target agent: transaction node.
    State updates: active_agent → "transaction".
    Use when: the orchestrator's intent classification determines the customer
    wants order history information — invoices, past purchases, spending totals,
    or line-item details — that requires database lookup.

    The reason parameter summarises why the transfer is happening — it appears in
    LangSmith traces and aids debugging of unexpected routing decisions.

    This transfer is traced so that LangSmith captures the routing decision — the
    reason parameter shows WHY the orchestrator chose to hand off, which is critical
    for debugging unexpected routing behavior. The active_agent state update means
    LangSmith traces will show which agent owned each conversation phase.
    """
    last_ai_message = next(
        msg for msg in reversed(runtime.state["messages"]) if isinstance(msg, AIMessage)
    )
    transfer_message = ToolMessage(
        content=f"Transferred to transaction agent. Reason: {reason}",
        tool_call_id=runtime.tool_call_id,
    )
    return Command(
        goto="transaction",
        update={
            "active_agent": "transaction",
            "messages": [last_ai_message, transfer_message],
        },
        graph=Command.PARENT,
    )


@tool
@traceable(name="Handoff: Transfer to Recommendations Agent")
def transfer_to_recommendations_agent(
    reason: str,
    runtime: ToolRuntime,
    context: str = "",
) -> Command:
    """Transfer control to the Recommendations agent.

    Target agent: recommendations node.
    State updates: active_agent → "recommendations". When context is provided, a
    HumanMessage containing that context is appended to the messages update so the
    Recommendations agent sees relevant background when it starts its turn.
    Use when: the customer asks for music suggestions, wants to discover new artists,
    or requests recommendations based on prior purchases or stated preferences.

    The optional context parameter passes relevant information from the calling agent,
    e.g. "customer just looked at invoice 42 which contained AC/DC tracks". This is
    added as a message so the Recommendations agent has purchase context without
    re-querying the database, enabling context like "recommend something similar to
    what I bought last time."

    This transfer is traced so that LangSmith captures the routing decision — the
    reason parameter shows WHY the agent chose to hand off, which is critical for
    debugging unexpected routing behavior. The active_agent state update means
    LangSmith traces will show which agent owned each conversation phase.
    """
    last_ai_message = next(
        msg for msg in reversed(runtime.state["messages"]) if isinstance(msg, AIMessage)
    )
    # Embed context in the ToolMessage rather than a separate HumanMessage.
    # A separate HumanMessage would render as a "HUMAN" bubble in LangSmith Studio
    # even though it is machine-generated context, not a real customer message.
    transfer_content = f"Transferred to recommendations agent. Reason: {reason}"
    if context:
        transfer_content += f"\n\nContext from previous agent:\n{context}"
    transfer_message = ToolMessage(
        content=transfer_content,
        tool_call_id=runtime.tool_call_id,
    )
    return Command(
        goto="recommendations",
        update={
            "active_agent": "recommendations",
            "messages": [last_ai_message, transfer_message],
        },
        graph=Command.PARENT,
    )


@tool
@traceable(name="Handoff: Transfer to Catalog Agent")
def transfer_to_catalog_agent(reason: str, runtime: ToolRuntime) -> Command:
    """Transfer control to the Catalog agent.

    Target agent: catalog node.
    State updates: active_agent → "catalog".
    Use when: the customer wants to search or browse the music store catalog for
    specific tracks, albums, artists, or genres — without reference to their
    personal purchase history.

    The reason parameter summarises why the transfer is happening — it appears in
    LangSmith traces and aids debugging of unexpected routing decisions.

    This transfer is traced so that LangSmith captures the routing decision — the
    reason parameter shows WHY the agent chose to hand off, which is critical for
    debugging unexpected routing behavior. The active_agent state update means
    LangSmith traces will show which agent owned each conversation phase.
    """
    last_ai_message = next(
        msg for msg in reversed(runtime.state["messages"]) if isinstance(msg, AIMessage)
    )
    transfer_message = ToolMessage(
        content=f"Transferred to catalog agent. Reason: {reason}",
        tool_call_id=runtime.tool_call_id,
    )
    return Command(
        goto="catalog",
        update={
            "active_agent": "catalog",
            "messages": [last_ai_message, transfer_message],
        },
        graph=Command.PARENT,
    )


@tool
@traceable(name="Handoff: Transfer to Escalation Agent")
def transfer_to_escalation_agent(
    reason: str,
    unresolved_request: str,
    runtime: ToolRuntime,
) -> Command:
    """Transfer control to the Escalation agent.

    Target agent: escalation node.
    State updates: active_agent → "escalation", unresolved_request → the provided
    value so the Escalation agent can auto-populate the support form without asking
    the customer to repeat themselves.
    Use when: the customer explicitly asks for a human, the request is outside the
    bot's capabilities (e.g., refunds, account changes), or the customer expresses
    significant frustration that the bot cannot resolve.

    The unresolved_request parameter captures what the customer asked for that the
    system cannot fulfil. It is stored in BotState.unresolved_request and read by
    the Escalation agent to pre-populate the support ticket form, avoiding the
    friction of asking a frustrated customer to repeat their problem.

    This transfer is traced so that LangSmith captures the routing decision — the
    reason parameter shows WHY the agent chose to hand off, which is critical for
    debugging unexpected routing behavior. The active_agent state update means
    LangSmith traces will show which agent owned each conversation phase.
    """
    last_ai_message = next(
        msg for msg in reversed(runtime.state["messages"]) if isinstance(msg, AIMessage)
    )
    transfer_message = ToolMessage(
        content=f"Transferred to escalation agent. Reason: {reason}",
        tool_call_id=runtime.tool_call_id,
    )
    return Command(
        goto="escalation",
        update={
            "active_agent": "escalation",
            "unresolved_request": unresolved_request,
            "messages": [last_ai_message, transfer_message],
        },
        graph=Command.PARENT,
    )


# Each agent is constructed with only the transfer tools it needs. This prevents agents
# from making routing decisions outside their responsibility — the Transaction agent
# cannot transfer directly to the Escalation agent, enforcing a clean handoff hierarchy.

ORCHESTRATOR_TRANSFER_TOOLS = [
    transfer_to_transaction_agent,
    transfer_to_recommendations_agent,
    transfer_to_catalog_agent,
    transfer_to_escalation_agent,
]

TRANSACTION_TRANSFER_TOOLS = [
    transfer_to_recommendations_agent,
    transfer_to_orchestrator,
]

RECOMMENDATIONS_TRANSFER_TOOLS = [
    transfer_to_catalog_agent,
    transfer_to_orchestrator,
]

CATALOG_TRANSFER_TOOLS = [
    transfer_to_escalation_agent,
    transfer_to_orchestrator,
]

ESCALATION_TRANSFER_TOOLS = [
    transfer_to_orchestrator,
]
