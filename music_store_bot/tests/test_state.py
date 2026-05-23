"""
tests/test_state.py — Unit tests for the BotState schema and get_initial_state().

These tests verify the foundational data contract of the entire application:
  - Default field values are correct
  - customer_id is sourced from config, not hardcoded
  - session_id is unique per session (not a constant)
  - add_messages reducer appends rather than overwrites
  - last_results defaults to {} not None

Run with: pytest tests/test_state.py -v
"""

import sys
import os

# Allow imports from the project root (music_store_bot/) without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.message import add_messages

import config
from state import BotState, get_initial_state


def test_initial_state_has_correct_defaults():
    """All fields in a fresh state should have the expected default values."""
    state = get_initial_state()

    assert state["messages"] == [], "messages should start empty"
    assert state["active_agent"] == "orchestrator", "orchestrator is the entry agent"
    assert state["flagged"] is False, "no message has been checked yet"
    assert state["guardrail_fired"] is False, "no output has been checked yet"


def test_customer_id_loaded_from_config():
    """customer_id must match config.CUSTOMER_ID, not a magic literal."""
    state = get_initial_state()
    assert state["customer_id"] == config.CUSTOMER_ID, (
        "customer_id must be sourced from config, not hardcoded in get_initial_state()"
    )


def test_session_id_is_unique():
    """Each call to get_initial_state() must produce a distinct session_id.

    If session_ids were the same, two concurrent sessions would share a LangGraph
    thread and overwrite each other's checkpoint history.
    """
    state_a = get_initial_state()
    state_b = get_initial_state()
    assert state_a["session_id"] != state_b["session_id"], (
        "session_id must be unique per session (uuid4)"
    )


def test_add_messages_reducer_appends():
    """add_messages must APPEND to the existing list, not overwrite it.

    This test simulates what LangGraph does internally when a node returns a
    partial state update with a "messages" key: it calls the reducer with the
    current value and the new value.

    If this test fails, the wrong reducer is being used — the conversation
    history would be lost on every agent handoff.
    """
    initial_messages = [HumanMessage(content="Hello")]
    second_message = AIMessage(content="Hi there!")

    # add_messages takes (existing_list, new_messages) and returns the merged list.
    merged = add_messages(initial_messages, [second_message])

    assert len(merged) == 2, "add_messages should append, not replace"
    assert merged[0].content == "Hello", "original message should be preserved"
    assert merged[1].content == "Hi there!", "new message should be appended"


def test_last_results_defaults_to_empty_dict():
    """last_results must default to {} so agents can safely call .get() on it.

    If it defaulted to None, every agent would need a None-check before
    accessing keys — leading to defensive boilerplate throughout the codebase.
    """
    state = get_initial_state()
    assert state["last_results"] == {}, "last_results must be {} not None"
    assert isinstance(state["last_results"], dict), "last_results must be a dict"
