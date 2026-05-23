"""
tests/test_sql_tools.py — Integration tests for the SQL query tools.

All tests hit the REAL Chinook database (no mocks). This ensures the SQL is
valid, the schema matches what the tools expect, and data isolation logic works
against actual rows — not against in-memory stubs that could diverge from
production behaviour.

Prerequisites:
  - chinook.db must exist in music_store_bot/ (created by initialise_database()).
  - The ensure_database autouse fixture calls initialise_database() automatically.

Run with: pytest tests/test_sql_tools.py -v
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest

from database import get_connection, initialise_database
from tools.sql_tools import (
    get_customer_invoices,
    get_invoice_line_items,
    get_customer_purchase_history_by_genre,
    search_catalog_by_genre_and_artist,
    search_catalog_by_title,
    get_catalog_genres,
)


@pytest.fixture(autouse=True)
def ensure_database():
    """Ensure the Chinook database exists before any test runs.

    autouse=True means this fixture runs for every test in this module without
    explicit invocation. initialise_database() is idempotent — it does nothing
    if chinook.db already exists.
    """
    initialise_database()


# ── Customer Invoice Tests ─────────────────────────────────────────────────────

def test_get_customer_invoices_returns_results():
    """Customer 1 must have at least one invoice in the Chinook dataset."""
    result = get_customer_invoices.invoke({"customer_id": "1"})
    assert isinstance(result, str), "Tool must return a string"
    assert result != "(no results)", "Customer 1 must have at least one invoice"
    assert "Error" not in result, f"Unexpected error: {result}"
    # The formatted table must contain an invoice ID row.
    assert "InvoiceId" in result, "Result must include a table header"


def test_get_customer_invoices_returns_only_that_customers_data():
    """Customer 1's invoice IDs must not overlap with customer 2's invoice IDs.

    This verifies the WHERE CustomerId = ? clause actually filters by customer —
    not just that the query runs without error.
    """
    # Retrieve customer 2's invoice IDs directly from the DB (ground truth).
    conn = get_connection()
    try:
        c2_rows = conn.execute(
            "SELECT InvoiceId FROM Invoice WHERE CustomerId = 2"
        ).fetchall()
    finally:
        conn.close()

    c2_invoice_ids = {str(row[0]) for row in c2_rows}
    assert c2_invoice_ids, "Customer 2 must have invoices for this test to be meaningful"

    # Get customer 1's invoices via the tool (limit high enough to get all).
    result = get_customer_invoices.invoke({"customer_id": "1", "limit": 50})
    assert "Error" not in result

    # The result table lists InvoiceId values; assert none are from customer 2.
    # Each InvoiceId is an integer; scan the result text for each c2 invoice ID.
    for inv_id in c2_invoice_ids:
        # Check that the ID does not appear as the first column in any data row.
        # The table format is: id  date  total  items — so customer 2 IDs should
        # not appear as leading tokens in any line after the header.
        for line in result.splitlines()[2:]:  # skip header and separator
            first_token = line.strip().split()[0] if line.strip() else ""
            assert first_token != inv_id, (
                f"Customer 1's results contained invoice {inv_id} which belongs to customer 2"
            )


# ── Invoice Line Item Isolation Tests ─────────────────────────────────────────

def test_get_invoice_line_items_enforces_customer_isolation():
    """Requesting customer 2's invoice using customer 1's ID must be rejected.

    This is the critical data isolation test: the tool must verify invoice
    ownership before returning line items. Returning actual line items here
    would be a data leak.
    """
    # Find an invoice that definitively belongs to customer 2.
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT InvoiceId FROM Invoice WHERE CustomerId = 2 LIMIT 1"
        ).fetchone()
    finally:
        conn.close()

    assert row is not None, "Customer 2 must have at least one invoice"
    c2_invoice_id = row[0]

    # Attempt to retrieve line items for customer 2's invoice as customer 1.
    result = get_invoice_line_items.invoke(
        {"customer_id": "1", "invoice_id": c2_invoice_id}
    )

    assert isinstance(result, str)
    # The tool must return an error/not-found message, NOT the actual line items.
    # A successful data leak would include track column headers in the result.
    assert "Track" not in result or "not found" in result.lower() or "Error" in result, (
        f"Tool returned line items for another customer's invoice: {result[:200]}"
    )
    # More specifically: the tool must say the invoice was not found for this customer.
    assert "not found" in result.lower() or "Error" in result.lower(), (
        f"Expected a not-found or error message, got: {result}"
    )


# ── Catalog Search Validation Tests ───────────────────────────────────────────

def test_search_catalog_requires_at_least_one_param():
    """Calling search_catalog_by_genre_and_artist with both params empty must return an error."""
    result = search_catalog_by_genre_and_artist.invoke({"genre": "", "artist": ""})
    assert isinstance(result, str)
    assert "Error" in result, (
        f"Expected an error message when both genre and artist are empty, got: {result}"
    )


def test_search_catalog_by_genre_returns_results():
    """Searching for 'Rock' must return at least one track."""
    result = search_catalog_by_genre_and_artist.invoke({"genre": "Rock", "artist": ""})
    assert isinstance(result, str)
    assert "Error" not in result, f"Unexpected error: {result}"
    assert result != "(no results)", "Genre search for 'Rock' must return tracks"
    assert "Track" in result, "Result must include the Track column header"


def test_search_catalog_by_artist_returns_results():
    """Searching for artist 'AC/DC' must return at least one track."""
    result = search_catalog_by_genre_and_artist.invoke({"genre": "", "artist": "AC/DC"})
    assert isinstance(result, str)
    assert "Error" not in result, f"Unexpected error: {result}"
    assert result != "(no results)", "Artist search for 'AC/DC' must return tracks"
    assert "AC/DC" in result, "Result must include AC/DC in the Artist column"


# ── Title Search Tests ─────────────────────────────────────────────────────────

def test_search_catalog_by_title_returns_results():
    """Searching for 'Highway' must return at least one matching track or album."""
    result = search_catalog_by_title.invoke({"query": "Highway"})
    assert isinstance(result, str)
    assert "Error" not in result, f"Unexpected error: {result}"
    assert result != f"No tracks found matching 'Highway'.", (
        "Title search for 'Highway' must return at least one result"
    )
    assert "Track" in result, "Result must include the Track column header"


# ── Genre List Tests ───────────────────────────────────────────────────────────

def test_get_catalog_genres_returns_list():
    """The catalog must contain at least 5 genres."""
    result = get_catalog_genres.invoke({})
    assert isinstance(result, str)
    assert "Error" not in result, f"Unexpected error: {result}"
    genres = [line for line in result.splitlines() if line.strip().startswith("-")]
    assert len(genres) >= 5, (
        f"Expected at least 5 genres, got {len(genres)}: {result}"
    )


# ── Purchase History Tests ─────────────────────────────────────────────────────

def test_get_customer_purchase_history_by_genre_returns_ranked_list():
    """Customer 1 must have genre purchase data ordered by count descending."""
    result = get_customer_purchase_history_by_genre.invoke({"customer_id": "1"})
    assert isinstance(result, str)
    assert "Error" not in result, f"Unexpected error: {result}"
    assert result != "(no results)", "Customer 1 must have purchase history"
    assert "Genre" in result, "Result must include the Genre column header"

    # Verify the ordering: extract the count (second column) from each data row
    # and confirm each is >= the next (descending order).
    data_lines = result.splitlines()[2:]  # skip header and separator
    counts = []
    for line in data_lines:
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                counts.append(int(parts[-1]))
            except ValueError:
                pass  # skip lines that don't parse cleanly

    assert counts, "Must have at least one data row with a parseable count"
    for i in range(len(counts) - 1):
        assert counts[i] >= counts[i + 1], (
            f"Purchase history not ordered descending: {counts[i]} < {counts[i+1]}"
        )
