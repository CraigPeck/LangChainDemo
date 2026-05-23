"""
config.py — Environment configuration for the Music Store Bot.

Layer: Foundation / Cross-cutting concern.
Every module in this project imports from here rather than reading os.environ
directly. This single point of truth makes it trivial to swap values for tests
or different deployment environments without hunting through call sites.

LangSmith tracing note: setting LANGSMITH_TRACING=true is sufficient to capture
automatic traces for ALL LangGraph node invocations, edges, and LLM calls.
No instrumentation code is needed inside the nodes themselves — LangGraph
instruments them at compile time. The @traceable decorator (from langsmith) is
only needed for standalone helper functions that run OUTSIDE a LangGraph node
(e.g., the database initialisation function in database.py).
"""

import os
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

# Walk up the directory tree to find the nearest .env file. This works whether
# the .env lives in music_store_bot/ or in the parent project directory.
load_dotenv(dotenv_path=find_dotenv(usecwd=False), override=False)

# ── Model Provider ────────────────────────────────────────────────────────────

# Anthropic API key consumed by langchain-anthropic's ChatAnthropic.
ANTHROPIC_API_KEY: str = os.environ["ANTHROPIC_API_KEY"]

# The Anthropic model identifier used by all agents and the orchestrator.
# Default to claude-sonnet-4-6; override via .env for cost or capability tuning.
MODEL_NAME: str = os.getenv("MODEL_NAME", "claude-sonnet-4-6")

# ── LangSmith Observability ───────────────────────────────────────────────────

# LangSmith API key. When LANGSMITH_TRACING=true this key is picked up
# automatically by the LangSmith SDK — no explicit client initialisation needed.
LANGSMITH_API_KEY: str = os.getenv("LANGSMITH_API_KEY", "")

# Project name that groups all traces in the LangSmith UI.
LANGSMITH_PROJECT: str = os.getenv("LANGSMITH_PROJECT", "music-store-bot")

# String "true" / "false" — consumed directly by the LangSmith SDK via env var.
# Kept here for documentation purposes; the SDK reads it from os.environ itself.
LANGSMITH_TRACING: str = os.getenv("LANGSMITH_TRACING", "true")

# ── Demo / Session Configuration ──────────────────────────────────────────────

# The authenticated customer for this demo session.
# SECURITY: This value is read from the environment once at startup and injected
# into BotState.customer_id. It is NEVER derived from user input. Every SQL
# query tool is parameterized by this value, providing customer data isolation
# (Layer 1 of the three-layer isolation approach: env-injected ID → state →
# parameterized SQL).
CUSTOMER_ID: str = os.getenv("CUSTOMER_ID", "1")

# Path to the Chinook SQLite database file. Can be relative (resolved from the
# music_store_bot/ directory) or absolute.
DATABASE_PATH: str = os.getenv("DATABASE_PATH", "chinook.db")

# Path to the SQLite file used by SqliteSaver for LangGraph checkpointing.
# A separate file from chinook.db keeps conversation state isolated from
# catalog data. langgraph dev uses its own managed database, so this path
# only matters when running the CLI or tests locally.
CHECKPOINT_DB_PATH: str = os.getenv("CHECKPOINT_DB_PATH", "checkpoints.db")
