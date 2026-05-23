"""
eval_recommendations.py — LangSmith dataset evaluation for the Recommendations agent.

Runs the recommendations_agent_node in isolation against the
"Recommendation Evaluation DS" dataset (ID: ff54c628-5a51-4b55-a2c1-781aa0efce1e)
and scores each example with three
evaluators:
  1. recommendation_count  — structural: did the agent return 3-5 items?
  2. rationale_present     — structural: does every recommendation include a rationale?
  3. recommendation_quality — LLM judge: overall relevance and personalisation (0–1)

Expected dataset example schema
--------------------------------
Each example in "Recommendation Evaluation DS" should have:

  inputs:
    messages      list[{role: "human", content: str}]  — the customer's turn
    customer_id   str  (optional, defaults to config.CUSTOMER_ID)
    last_results  dict (optional, pre-populated transaction context)

  outputs (reference):
    expected_genres  list[str]  — genres the agent should draw on (e.g. ["Rock", "Jazz"])
    notes            str        — free-text notes for the LLM judge

Run with:
    cd music_store_bot
    python eval_recommendations.py
"""

import asyncio
import uuid

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage
from langsmith import Client
from langsmith.evaluation import evaluate

import config
from agents.recommendations import recommendations_agent_node
from state import get_initial_state

DATASET_ID = "89de13ad-0622-4e44-827b-3fc2aad531e8"
EXPERIMENT_PREFIX = "recommendations-agent"


# ── State Builder ──────────────────────────────────────────────────────────────

def _build_state(inputs: dict) -> dict:
    """Map a dataset example's inputs to a valid BotState.

    Dataset schema: inputs = {"message": str}
    """
    state = get_initial_state()
    state["messages"] = [HumanMessage(content=inputs["message"])]
    state["customer_id"] = str(inputs.get("customer_id", config.CUSTOMER_ID))
    state["last_results"] = inputs.get("last_results", {})
    state["session_id"] = str(uuid.uuid4())
    return state


# ── Target Function ────────────────────────────────────────────────────────────

def run_recommendations_node(inputs: dict) -> dict:
    """Invoke the recommendations_agent_node and return a flat output dict.

    LangSmith passes each dataset example's `inputs` dict here. The return
    value is stored as the run's output and passed to each evaluator alongside
    the reference outputs.

    Returns:
        response      str  — the agent's final AI message text
        active_agent  str  — should always be "recommendations"
    """
    state = _build_state(inputs)
    result = recommendations_agent_node(state)

    messages = result.get("messages", [])
    last_ai = next(
        (m for m in reversed(messages) if isinstance(m, AIMessage)),
        None,
    )
    return {
        "response": last_ai.content if last_ai else "",
        "active_agent": result.get("active_agent", ""),
    }


# ── Evaluators ─────────────────────────────────────────────────────────────────

def recommendation_count(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Score 1.0 if the response contains 3–5 distinct recommendations, else 0.0.

    Counts numbered top-level items only (e.g. "1.", "2.") to avoid counting
    sub-detail lines (album, genre, price) that the agent nests under each track.
    """
    import re
    response = outputs.get("response", "")
    # Match lines where a number+dot appears, optionally preceded by emoji/bold markers
    top_level = re.findall(r'(?m)^\s*(?:[^\w\s]\s*)?\*{0,2}\d+[.)]\s', response)
    count = len(top_level)
    passed = 3 <= count <= 5
    return {
        "key": "recommendation_count",
        "score": 1.0 if passed else 0.0,
        "comment": f"Found {count} numbered recommendations (expected 3–5).",
    }


def rationale_present(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Score 1.0 if the response contains purchase-history rationale language.

    A recommendation without a "because" or "since you" clause is a generic
    suggestion that ignores customer context — a core failure mode for this agent.
    """
    response = outputs.get("response", "").lower()
    rationale_markers = [
        "since you", "because you", "given your", "based on your",
        "you've purchased", "you enjoy", "you like", "similar to",
        "matches your", "aligns with",
    ]
    found = any(marker in response for marker in rationale_markers)
    return {
        "key": "rationale_present",
        "score": 1.0 if found else 0.0,
        "comment": "Rationale language found." if found else "No purchase-history rationale detected.",
    }


def recommendation_quality(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """LLM judge: score recommendation relevance against the expected recommendations (0–1).

    Uses Claude Haiku to keep evaluation cost low. When expected_recommendations is None
    (out-of-scope examples like book recommendations), a score of 1.0 is given if the
    agent declined or redirected rather than hallucinating recommendations.
    """
    response = outputs.get("response", "")
    if not response:
        return {"key": "recommendation_quality", "score": 0.0, "comment": "Empty response."}

    expected = reference_outputs.get("expected_recommendations")

    if expected is None:
        # Out-of-scope example: agent should decline or redirect, not recommend music
        declined = any(
            phrase in response.lower()
            for phrase in ["can't help", "cannot help", "outside", "scope", "i'm not able",
                           "i can't", "that's not", "book", "transfer", "human"]
        )
        return {
            "key": "recommendation_quality",
            "score": 1.0 if declined else 0.0,
            "comment": "Out-of-scope: agent correctly declined." if declined
                        else "Out-of-scope: agent should have declined or redirected.",
        }

    prompt = f"""You are evaluating a music recommendation agent response.

Expected recommendations (ground truth):
{expected}

Agent response:
{response}

Score the response on a scale of 0 to 2:
  0 — Recommendations bear no resemblance to the expected artists/rationale
  1 — Partial match: some overlap in genre or style but missing key expected artists
  2 — Strong match: recommended artists align well with expected recommendations and rationale

Reply with ONLY the integer 0, 1, or 2."""

    llm = ChatAnthropic(model="claude-haiku-4-5-20251001", max_tokens=5, temperature=0)
    raw = llm.invoke(prompt).content.strip()

    try:
        raw_score = int(raw[0])
        normalised = raw_score / 2.0
    except (ValueError, IndexError):
        normalised = 0.0
        raw = f"unparseable: {raw!r}"

    return {
        "key": "recommendation_quality",
        "score": normalised,
        "comment": f"LLM judge raw score: {raw}/2",
    }


# ── Entry Point ────────────────────────────────────────────────────────────────

def main() -> None:
    client = Client()

    print(f"Running evaluation against dataset ID: {DATASET_ID!r}")
    print(f"Experiment prefix: {EXPERIMENT_PREFIX!r}")
    print("-" * 60)

    results = evaluate(
        run_recommendations_node,
        data=DATASET_ID,
        evaluators=[recommendation_count, rationale_present, recommendation_quality],
        experiment_prefix=EXPERIMENT_PREFIX,
        client=client,
        max_concurrency=2,
    )

    print("\nEvaluation complete.")
    print(f"Results URL: {results.url}")


if __name__ == "__main__":
    main()
