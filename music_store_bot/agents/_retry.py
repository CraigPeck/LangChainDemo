"""
agents/_retry.py — Shared ModelRetryMiddleware instance for all agent nodes.

Pre-built LangChain middleware that automatically retries failed model calls
with exponential backoff. Applied to all four specialist agents so that
transient Anthropic API errors (500, 503, 529) are handled transparently.

on_failure="error" means the graph fails with the real exception if all retries
are exhausted — more honest than the default "continue" which feeds the agent a
synthetic error AIMessage it then tries to reason about.
"""

from langchain.agents.middleware import ModelRetryMiddleware

MODEL_RETRY = ModelRetryMiddleware(
    max_retries=3,
    backoff_factor=2.0,
    initial_delay=1.0,
    jitter=True,
    on_failure="error",
)
