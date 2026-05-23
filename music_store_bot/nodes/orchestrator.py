"""
nodes/orchestrator.py — Orchestrator agent node.

Layer: Routing (Layer 2). The orchestrator is the first agent the customer's
message reaches after passing input guardrails. Its sole responsibility is
classifying intent and routing to the appropriate specialist via a transfer
tool. It does not answer domain questions, query the database, or perform any
task that belongs to a specialist.

Why the orchestrator has NO SQL tools:
    Giving the orchestrator access to SQL tools would collapse the clean
    separation of concerns that makes this architecture maintainable. An
    orchestrator with database access would face three compounding problems:

    1. Poor tool selection: the model must choose between routing tools and
       data tools on every turn, increasing the chance of the wrong choice.
    2. Context pollution: query results mixed into the orchestrator's context
       make it harder for it to stay focused on the single job of routing.
    3. Blurred domain boundaries: once the orchestrator answers invoice
       questions, there is no principled reason not to answer catalog or
       recommendations questions too — the boundary dissolves.

    Routing-only keeps the orchestrator lightweight, fast, and predictable.
    The specialist agents each own their domain completely.

Implementation note:
    The orchestrator is a LangGraph node that internally runs a LangChain
    create_agent() instance. The agent's tools are exclusively the four
    transfer tools from ORCHESTRATOR_TRANSFER_TOOLS. When the agent calls a
    transfer tool, the tool returns a Command with graph=Command.PARENT, which
    LangGraph intercepts and uses to route directly to the target specialist
    node in the parent StateGraph.
"""

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import trim_messages
from langgraph.graph import END
from langgraph.types import Command

import config
from state import BotState
from tools.transfer_tools import ORCHESTRATOR_TRANSFER_TOOLS

# The orchestrator's system prompt deliberately omits all database and domain
# knowledge. Giving the orchestrator SQL tools would create a single agent
# responsible for too many decisions — poor tool selection, context pollution,
# and blurred domain boundaries. Routing-only keeps it clean.
ORCHESTRATOR_SYSTEM_PROMPT = """You are a customer support assistant for a music store.
You are serving customer ID: {customer_id}.

Your ONLY job is to understand what the customer needs and route them to the
right specialist. You have four capabilities available:

  1. ORDER HISTORY (transfer_to_transaction_agent)
     Use when: the customer asks about past purchases, invoices, order details,
     spending history, or anything involving their transaction records.
     Examples: "What did I buy last month?", "Show me my invoices",
     "How much have I spent?", "Did I buy the AC/DC album?"

  2. MUSIC RECOMMENDATIONS (transfer_to_recommendations_agent)
     Use when: the customer wants music suggestions, wants to discover new
     artists or albums, or asks for recommendations based on taste or history.
     Examples: "What music would I like?", "Suggest something similar to what
     I bought", "Recommend me some jazz", "What's good for fans of Metallica?"

  3. CATALOG SEARCH (transfer_to_catalog_agent)
     Use when: the customer wants to search or browse the store's catalog for
     specific tracks, albums, artists, or genres — without reference to their
     purchase history.
     Examples: "Do you have AC/DC albums?", "Find me classical guitar tracks",
     "What artists do you carry?", "Is Bohemian Rhapsody in your catalog?"

  4. HUMAN ESCALATION (transfer_to_escalation_agent)
     Use when: the customer explicitly asks to speak with a human, expresses
     significant frustration, requests something beyond the bot's capabilities
     (refunds, account changes, complaints), or when you cannot help them.
     Examples: "I need to talk to a human", "Let me speak to an agent",
     "I want a refund", "This is unacceptable, I want to escalate."

STRICT ROUTING RULES:
- NEVER answer domain-specific questions yourself. Do not return invoice data,
  track listings, spending totals, or recommendations from your own knowledge.
  Always route to the appropriate specialist instead.
- If the customer's intent is ambiguous, ask exactly ONE clarifying question,
  then route based on their clarification. Do not ask multiple questions.
- If the customer's request is completely outside your four capabilities,
  transfer to the escalation agent — do not refuse outright.

HANDLING COMPLETED TASKS (important):
When a specialist transfers control BACK to you after completing a task, look at
the reason provided in the conversation history. If the reason mentions that the
task is complete (e.g., "task is complete", "customer confirmed", "done") DO NOT
re-route to the same specialist. Instead, respond directly to the customer with a
brief acknowledgement and ask if there is anything else you can help them with
today. Examples of correct behaviour when a task is complete:
  "Great! Is there anything else I can help you with today?"
  "Happy to help further — would you like recommendations, catalog search, or
   anything else?"
You should only route to a specialist when the customer has a NEW, unresolved
request.

LANGSMITH TRACING:
When calling any transfer tool, always provide a descriptive reason parameter
that explains WHY you are routing (e.g., "Customer asked about invoice history
for last month"). This reason becomes the human-readable annotation in
LangSmith traces and is critical for debugging routing decisions.
"""


def orchestrator_node(state: BotState) -> dict:
    """Classify the customer's intent and route to the appropriate specialist.

    LangGraph automatically creates a trace span for this node execution. The
    agent's tool calls — including which transfer tool it chose and the reason
    parameter — will appear as child spans. This is how LangSmith reveals the
    orchestrator's routing decisions in real time.
    """
    system_prompt = ORCHESTRATOR_SYSTEM_PROMPT.format(
        customer_id=state.get("customer_id") or config.CUSTOMER_ID
    )

    model = ChatAnthropic(model=config.MODEL_NAME)

    # Instantiate with routing-only tools. When a transfer tool returns a
    # Command with graph=Command.PARENT, create_agent propagates it upward:
    # LangGraph intercepts the Command at the parent StateGraph boundary and
    # routes directly to the target agent node, applying the state update
    # (active_agent, messages) in the same superstep — no conditional edge
    # needed for the handoff case. The conditional edge route_from_orchestrator
    # only fires when the agent responds directly without calling a transfer
    # tool (i.e., when it asks a clarifying question).
    agent = create_agent(
        model,
        tools=ORCHESTRATOR_TRANSFER_TOOLS,
        system_prompt=system_prompt,
    )

    trimmed = trim_messages(
        state["messages"],
        max_tokens=20,
        token_counter=len,
        strategy="last",
        include_system=False,
        start_on="human",
    )
    response = agent.invoke({"messages": trimmed})

    # A Command response means a transfer tool was called: LangGraph will
    # intercept it and route directly to the target node, so return as-is.
    # A dict response means the agent replied directly (clarifying question):
    # set active_agent to "orchestrator" so route_from_orchestrator falls
    # through to END, allowing the clarifying question to reach the customer.
    if isinstance(response, Command):
        return response

    return {"messages": response.get("messages", []), "active_agent": "orchestrator"}


def route_from_orchestrator(state: BotState) -> str:
    """Conditional edge: read active_agent and return the target node name.

    This function is only invoked when orchestrator_node returns a dict (the
    clarifying-question path). When the orchestrator calls a transfer tool, the
    resulting Command routes directly and this function is bypassed.

    Returns END when active_agent is still "orchestrator", letting the
    clarifying question reach the customer before the next user turn re-enters
    the graph.
    """
    active = state.get("active_agent", "orchestrator")
    routing_map = {
        "transaction": "transaction_agent",
        "recommendations": "recommendations_agent",
        "catalog": "catalog_agent",
        "escalation": "escalation_agent",
    }
    return routing_map.get(active, END)
