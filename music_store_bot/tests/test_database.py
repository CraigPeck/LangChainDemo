"""
tests/test_database.py — Integration tests for the Chinook database layer.

These tests hit the REAL database (not a mock). The reason: a mock could pass
even if the schema was wrong, the SQL was malformed, or the seed data was
missing. Real integration tests caught exactly those bugs in the original
Chinook project when the SQL seed file format changed between versions.

Prerequisites:
  - chinook.db must exist in music_store_bot/ before running these tests.
  - Call initialise_database() once (or run main.py) to create it.
  - Alternatively, pytest will call initialise_database() via the autouse
    fixture below if the file is missing.

Run with: pytest tests/test_database.py -v
"""

import sys
import os
import sqlite3

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest

from database import get_connection, get_schema_summary, initialise_database


@pytest.fixture(autouse=True)
def ensure_database():
    """Ensure the Chinook database is initialised before any test runs.

    autouse=True means this fixture runs automatically for every test in this
    module — no need to call it explicitly. It calls initialise_database()
    which is idempotent (does nothing if chinook.db already exists).
    """
    initialise_database()


def test_connection_returns_valid_connection():
    """get_connection() must return a usable sqlite3.Connection object."""
    conn = get_connection()
    try:
        assert isinstance(conn, sqlite3.Connection), (
            "get_connection() must return a sqlite3.Connection"
        )
        # A trivial query to confirm the connection is live.
        result = conn.execute("SELECT 1").fetchone()
        assert result == (1,), "Connection must be able to execute queries"
    finally:
        conn.close()


def test_customer_table_exists():
    """The Customer table must exist and contain rows."""
    conn = get_connection()
    try:
        rows = conn.execute("SELECT COUNT(*) FROM Customer").fetchone()
        assert rows is not None, "Customer table must be queryable"
        assert rows[0] > 0, "Customer table must contain at least one row"
    finally:
        conn.close()


def test_invoice_table_exists():
    """The Invoice table must exist and contain rows."""
    conn = get_connection()
    try:
        rows = conn.execute("SELECT COUNT(*) FROM Invoice").fetchone()
        assert rows is not None, "Invoice table must be queryable"
        assert rows[0] > 0, "Invoice table must contain at least one row"
    finally:
        conn.close()


def test_schema_summary_is_non_empty_string():
    """get_schema_summary() must return a non-empty string.

    The schema summary is injected into agent system prompts. If it's empty,
    agents will hallucinate column names rather than querying correctly.
    """
    summary = get_schema_summary()
    assert isinstance(summary, str), "get_schema_summary() must return a str"
    assert len(summary.strip()) > 0, "Schema summary must not be empty"
    # Spot-check that key table names appear — agents rely on these.
    for expected_table in ("Customer", "Invoice", "Track", "Artist", "Genre"):
        assert expected_table in summary, (
            f"Schema summary must mention the {expected_table} table"
        )


def test_customer_1_exists():
    """Chinook customer ID 1 must exist — this is the hardcoded demo customer.

    If this test fails, the demo is broken at the most basic level: the
    transaction agent would return empty results for every query.
    """
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT CustomerId, FirstName, LastName FROM Customer WHERE CustomerId = ?",
            (1,),
        ).fetchone()
        assert row is not None, "Customer with ID 1 must exist in the Chinook database"
        customer_id, first_name, last_name = row
        assert customer_id == 1, "Returned CustomerId must be 1"
        assert first_name, "Customer must have a FirstName"
        assert last_name, "Customer must have a LastName"
    finally:
        conn.close()
