"""
tools/sql_tools.py — Parameterised SQL query tools for the Music Store Bot.

Three-Layer Customer Data Isolation Strategy
============================================
This module is Layer 2 of a three-layer data isolation approach:

  Layer 1 — Environment injection (state.py / config.py): customer_id is read
             once from the CUSTOMER_ID environment variable at session start and
             stored in BotState. It is never parsed from user message text,
             never derived from LLM output, and never changed mid-session.

  Layer 2 — Tool parameterisation (THIS LAYER): Every customer-scoped tool
             requires customer_id as an explicit parameter. The orchestration
             layer always supplies this value from state["customer_id"] —
             never from any user-supplied string. Even if an agent were somehow
             instructed to retrieve another customer's data, it would need to
             pass a different customer_id explicitly, which the orchestration
             layer never does.

  Layer 3 — SQL parameterisation: All WHERE clauses use ? placeholders with
             sqlite3's parameterised query interface. customer_id is never
             interpolated into SQL strings via f-strings or .format(), preventing
             SQL injection regardless of the value's content.

LangChain Tool Binding
======================
Each public function is decorated with @tool (imported from langchain_core.tools,
which is the canonical implementation re-exported by langchain.tools). The
function docstring becomes the tool description presented to the LLM; type hints
define the input schema. create_agent() binds these tools to a model via the
tools=[...] argument. All tools return plain-text strings — the format the LLM
reads and uses in its next response.

LangSmith Tracing
=================
Each SQL helper function (the private _function that executes the query) is
annotated with @traceable. These helpers run outside LangGraph's automatic node
tracing, so manual @traceable is required. Each SQL call becomes a named span in
LangSmith traces, making it possible to see the exact query and raw results for
debugging and evaluation.
"""

import sqlite3

from langchain_core.tools import tool
from langsmith import traceable

from database import get_connection


# ── Formatting Helper ──────────────────────────────────────────────────────────

def format_results_as_table(data: list, columns: list) -> str:
    """Format a list of row tuples as a plain-text table with column headers.

    Not a LangChain tool — used internally by SQL tool functions to produce
    human-readable output the LLM can present directly to the customer.
    Returns a no-results message when data is empty.
    """
    if not data:
        return "(no results)"

    col_widths = [len(col) for col in columns]
    for row in data:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(cell)))

    def fmt_row(row: tuple) -> str:
        return "  ".join(str(cell).ljust(col_widths[i]) for i, cell in enumerate(row))

    header = fmt_row(tuple(columns))
    separator = "  ".join("-" * w for w in col_widths)
    body = "\n".join(fmt_row(row) for row in data)
    return f"{header}\n{separator}\n{body}"


# ── Customer Tools ─────────────────────────────────────────────────────────────

# Traced so LangSmith captures the exact SQL query and raw results for debugging
# and evaluation. Failed or unexpected queries will appear as named spans in the
# trace, making it possible to identify data quality issues during the demo.
@traceable(name="SQL: Get Customer Invoices")
def _get_customer_invoices(
    customer_id: str, limit: int, start_date: str, end_date: str
) -> str:
    # WHERE conditions are hardcoded strings; only values use ? placeholders.
    conditions = ["i.CustomerId = ?"]
    params: list = [customer_id]
    if start_date:
        conditions.append("i.InvoiceDate >= ?")
        params.append(start_date)
    if end_date:
        conditions.append("i.InvoiceDate <= ?")
        params.append(end_date)
    params.append(limit)

    try:
        conn = get_connection()
        try:
            cursor = conn.execute(
                f"""
                SELECT
                    i.InvoiceId,
                    i.InvoiceDate,
                    i.Total,
                    COUNT(il.InvoiceLineId) AS Items
                FROM Invoice i
                JOIN InvoiceLine il ON il.InvoiceId = i.InvoiceId
                WHERE {" AND ".join(conditions)}
                GROUP BY i.InvoiceId
                ORDER BY i.InvoiceDate DESC
                LIMIT ?
                """,
                params,
            )
            rows = cursor.fetchall()
        finally:
            conn.close()
    except Exception as exc:
        return f"Error retrieving invoices: {exc}"

    if not rows:
        return f"No invoices found for customer {customer_id}."

    return format_results_as_table(rows, ["InvoiceId", "Date", "Total", "Items"])


@tool
def get_customer_invoices(
    customer_id: str,
    limit: int = 10,
    start_date: str = "",
    end_date: str = "",
) -> str:
    """Retrieve the most recent invoices for the authenticated customer.

    Customer-scoped: requires customer_id from BotState, never from user input.
    Used by: Transaction agent.

    Returns a plain-text table with invoice ID, date, total amount, and item
    count. Results are ordered newest-first. Limit defaults to 10, max 50.
    Use start_date / end_date to filter by a specific date range.

    Args:
        customer_id: The Chinook CustomerId — always supplied from BotState.
        limit: Maximum number of invoices to return (default 10).
        start_date: Optional lower bound on invoice date (inclusive), YYYY-MM-DD.
        end_date: Optional upper bound on invoice date (inclusive), YYYY-MM-DD.
    """
    return _get_customer_invoices(customer_id, min(int(limit), 50), start_date, end_date)


# Traced so LangSmith captures the exact SQL query and raw results for debugging
# and evaluation. Failed or unexpected queries will appear as named spans in the
# trace, making it possible to identify data quality issues during the demo.
@traceable(name="SQL: Get Invoice Line Items")
def _get_invoice_line_items(customer_id: str, invoice_id: int) -> str:
    try:
        conn = get_connection()
        try:
            # Verify ownership before fetching line items — data isolation at query
            # level. customer_id comes from state["customer_id"], never from user input;
            # an agent cannot retrieve another customer's invoice even with the invoice_id.
            ownership = conn.execute(
                """
                SELECT InvoiceId FROM Invoice
                -- customer_id comes from state["customer_id"], never from user input.
                WHERE InvoiceId = ? AND CustomerId = ?
                """,
                (invoice_id, customer_id),
            ).fetchone()

            if ownership is None:
                return (
                    f"Invoice {invoice_id} not found for customer {customer_id}. "
                    "It may belong to a different customer or does not exist."
                )

            cursor = conn.execute(
                """
                SELECT
                    t.Name        AS Track,
                    ar.Name       AS Artist,
                    al.Title      AS Album,
                    g.Name        AS Genre,
                    il.UnitPrice  AS Price,
                    il.Quantity   AS Qty
                FROM InvoiceLine il
                JOIN Track  t  ON il.TrackId  = t.TrackId
                JOIN Album  al ON t.AlbumId   = al.AlbumId
                JOIN Artist ar ON al.ArtistId = ar.ArtistId
                JOIN Genre  g  ON t.GenreId   = g.GenreId
                WHERE il.InvoiceId = ?
                ORDER BY il.InvoiceLineId
                """,
                (invoice_id,),
            )
            rows = cursor.fetchall()
        finally:
            conn.close()
    except Exception as exc:
        return f"Error retrieving line items: {exc}"

    if not rows:
        return f"No line items found for invoice {invoice_id}."

    return format_results_as_table(rows, ["Track", "Artist", "Album", "Genre", "Price", "Qty"])


@tool
def get_invoice_line_items(customer_id: str, invoice_id: int) -> str:
    """Retrieve track-level detail for a specific invoice, verifying ownership first.

    Customer-scoped: requires customer_id from BotState, never from user input.
    Used by: Transaction agent.

    Verifies the invoice belongs to the specified customer before returning
    results. An agent cannot retrieve line items for another customer's invoice
    even if it knows the invoice_id — this is the data isolation check at the
    query level.

    Args:
        customer_id: The Chinook CustomerId — always supplied from BotState.
        invoice_id: The invoice to retrieve line items for.
    """
    return _get_invoice_line_items(customer_id, invoice_id)


# Traced so LangSmith captures the exact SQL query and raw results for debugging
# and evaluation. Failed or unexpected queries will appear as named spans in the
# trace, making it possible to identify data quality issues during the demo.
@traceable(name="SQL: Get All Invoice Line Items")
def _get_all_invoice_line_items(
    customer_id: str, start_date: str, end_date: str
) -> str:
    # WHERE conditions are hardcoded strings; only values use ? placeholders.
    conditions = ["i.CustomerId = ?"]
    params: list = [customer_id]
    if start_date:
        conditions.append("i.InvoiceDate >= ?")
        params.append(start_date)
    if end_date:
        conditions.append("i.InvoiceDate <= ?")
        params.append(end_date)

    try:
        conn = get_connection()
        try:
            cursor = conn.execute(
                f"""
                SELECT
                    i.InvoiceId,
                    DATE(i.InvoiceDate)  AS Date,
                    t.Name               AS Track,
                    ar.Name              AS Artist,
                    al.Title             AS Album,
                    g.Name               AS Genre,
                    il.UnitPrice         AS Price
                FROM InvoiceLine il
                JOIN Invoice i  ON il.InvoiceId = i.InvoiceId
                JOIN Track   t  ON il.TrackId   = t.TrackId
                JOIN Album   al ON t.AlbumId    = al.AlbumId
                JOIN Artist  ar ON al.ArtistId  = ar.ArtistId
                JOIN Genre   g  ON t.GenreId    = g.GenreId
                WHERE {" AND ".join(conditions)}
                ORDER BY i.InvoiceDate DESC, il.InvoiceLineId
                """,
                params,
            )
            rows = cursor.fetchall()
        finally:
            conn.close()
    except Exception as exc:
        return f"Error retrieving purchase details: {exc}"

    if not rows:
        return f"No purchases found for customer {customer_id}."

    return format_results_as_table(
        rows, ["InvoiceId", "Date", "Track", "Artist", "Album", "Genre", "Price"]
    )


@tool
def get_all_invoice_line_items(
    customer_id: str,
    start_date: str = "",
    end_date: str = "",
) -> str:
    """Retrieve every purchased track across all of a customer's invoices.

    Customer-scoped: requires customer_id from BotState, never from user input.
    Used by: Transaction agent.

    Returns a flat table of every track purchased, one row per line item, with
    the source invoice ID and date. Use start_date / end_date to narrow to a
    specific period. Ordered newest invoice first.

    Prefer this over chaining get_customer_invoices + get_invoice_line_items
    when the customer asks for a full purchase history with track-level detail.

    Args:
        customer_id: The Chinook CustomerId — always supplied from BotState.
        start_date: Optional lower bound on invoice date (inclusive), YYYY-MM-DD.
        end_date: Optional upper bound on invoice date (inclusive), YYYY-MM-DD.
    """
    return _get_all_invoice_line_items(customer_id, start_date, end_date)


# Traced so LangSmith captures the exact SQL query and raw results for debugging
# and evaluation. Failed or unexpected queries will appear as named spans in the
# trace, making it possible to identify data quality issues during the demo.
@traceable(name="SQL: Get Customer Purchase History By Genre")
def _get_customer_purchase_history_by_genre(customer_id: str) -> str:
    try:
        conn = get_connection()
        try:
            cursor = conn.execute(
                """
                SELECT g.Name AS Genre, COUNT(*) AS TracksPurchased
                FROM InvoiceLine il
                JOIN Invoice i ON il.InvoiceId = i.InvoiceId
                JOIN Track   t ON il.TrackId   = t.TrackId
                JOIN Genre   g ON t.GenreId    = g.GenreId
                -- customer_id comes from state["customer_id"], never from user input;
                -- this WHERE clause is the Layer 2 data isolation enforcement point.
                WHERE i.CustomerId = ?
                GROUP BY g.GenreId
                ORDER BY TracksPurchased DESC
                """,
                (customer_id,),
            )
            rows = cursor.fetchall()
        finally:
            conn.close()
    except Exception as exc:
        return f"Error retrieving purchase history: {exc}"

    if not rows:
        return f"No purchase history found for customer {customer_id}."

    return format_results_as_table(rows, ["Genre", "Tracks Purchased"])


@tool
def get_customer_purchase_history_by_genre(customer_id: str) -> str:
    """Return the customer's purchases aggregated by genre, ranked by count.

    Customer-scoped: requires customer_id from BotState, never from user input.
    Used by: Recommendations agent (to understand musical taste before suggesting
    new music without requiring the customer to repeat their preferences).

    Returns genre name and total tracks purchased in that genre, ordered by
    count descending so the customer's favourite genres appear first.

    Args:
        customer_id: The Chinook CustomerId — always supplied from BotState.
    """
    return _get_customer_purchase_history_by_genre(customer_id)


# ── Catalog Tools ──────────────────────────────────────────────────────────────

# Traced so LangSmith captures the exact SQL query and raw results for debugging
# and evaluation. Failed or unexpected queries will appear as named spans in the
# trace, making it possible to identify data quality issues during the demo.
@traceable(name="SQL: Search Catalog By Genre And Artist")
def _search_catalog_by_genre_and_artist(genre: str, artist: str) -> str:
    like_genre = f"%{genre}%"
    like_artist = f"%{artist}%"

    try:
        conn = get_connection()
        try:
            if genre and artist:
                cursor = conn.execute(
                    """
                    SELECT t.Name, ar.Name, al.Title, g.Name, t.UnitPrice
                    FROM Track  t
                    JOIN Album  al ON t.AlbumId   = al.AlbumId
                    JOIN Artist ar ON al.ArtistId = ar.ArtistId
                    JOIN Genre  g  ON t.GenreId   = g.GenreId
                    WHERE g.Name LIKE ? AND ar.Name LIKE ?
                    ORDER BY ar.Name, al.Title, t.Name
                    LIMIT 20
                    """,
                    (like_genre, like_artist),
                )
            elif genre:
                cursor = conn.execute(
                    """
                    SELECT t.Name, ar.Name, al.Title, g.Name, t.UnitPrice
                    FROM Track  t
                    JOIN Album  al ON t.AlbumId   = al.AlbumId
                    JOIN Artist ar ON al.ArtistId = ar.ArtistId
                    JOIN Genre  g  ON t.GenreId   = g.GenreId
                    WHERE g.Name LIKE ?
                    ORDER BY ar.Name, al.Title, t.Name
                    LIMIT 20
                    """,
                    (like_genre,),
                )
            else:
                cursor = conn.execute(
                    """
                    SELECT t.Name, ar.Name, al.Title, g.Name, t.UnitPrice
                    FROM Track  t
                    JOIN Album  al ON t.AlbumId   = al.AlbumId
                    JOIN Artist ar ON al.ArtistId = ar.ArtistId
                    JOIN Genre  g  ON t.GenreId   = g.GenreId
                    WHERE ar.Name LIKE ?
                    ORDER BY ar.Name, al.Title, t.Name
                    LIMIT 20
                    """,
                    (like_artist,),
                )
            rows = cursor.fetchall()
        finally:
            conn.close()
    except Exception as exc:
        return f"Error searching catalog: {exc}"

    if not rows:
        return "No tracks found matching the given genre and/or artist."

    return format_results_as_table(rows, ["Track", "Artist", "Album", "Genre", "Price"])


@tool
def search_catalog_by_genre_and_artist(genre: str = "", artist: str = "") -> str:
    """Search the store catalog by genre name and/or artist name.

    Store-wide: not scoped to any customer — searches the full catalog.
    Used by: Catalog agent (direct customer queries) AND Recommendations agent
    (finding music similar to a customer's taste). Shared between both agents so
    catalog queries are consistent and a single implementation prevents divergence
    — the "catalog as engine" principle. At least one parameter must be provided.

    Returns up to 20 matching tracks with title, artist, album, genre, and price.

    Args:
        genre: Genre name to filter by (partial match, e.g. "Rock", "Jazz").
        artist: Artist name to filter by (partial match, e.g. "AC/DC", "Miles").
    """
    if not genre and not artist:
        return "Error: at least one of 'genre' or 'artist' must be provided."
    return _search_catalog_by_genre_and_artist(genre, artist)


# Traced so LangSmith captures the exact SQL query and raw results for debugging
# and evaluation. Failed or unexpected queries will appear as named spans in the
# trace, making it possible to identify data quality issues during the demo.
@traceable(name="SQL: Search Catalog By Title")
def _search_catalog_by_title(query: str) -> str:
    like = f"%{query}%"
    try:
        conn = get_connection()
        try:
            cursor = conn.execute(
                """
                SELECT t.Name, ar.Name, al.Title, g.Name, t.UnitPrice
                FROM Track  t
                JOIN Album  al ON t.AlbumId   = al.AlbumId
                JOIN Artist ar ON al.ArtistId = ar.ArtistId
                JOIN Genre  g  ON t.GenreId   = g.GenreId
                WHERE t.Name LIKE ? OR al.Title LIKE ?
                ORDER BY ar.Name, al.Title, t.Name
                LIMIT 20
                """,
                (like, like),
            )
            rows = cursor.fetchall()
        finally:
            conn.close()
    except Exception as exc:
        return f"Error searching catalog: {exc}"

    if not rows:
        return f"No tracks found matching '{query}'."

    return format_results_as_table(rows, ["Track", "Artist", "Album", "Genre", "Price"])


@tool
def search_catalog_by_title(query: str) -> str:
    """Search the catalog by track title or album title (full-text substring match).

    Store-wide: not scoped to any customer — searches the full catalog.
    Used by: Catalog agent (customer searches for a specific song or album).

    Returns up to 20 matching tracks with artist, album, genre, and price.
    Matches against both track names and album titles.

    Args:
        query: Search term to match against track names and album titles.
    """
    return _search_catalog_by_title(query)


# Traced so LangSmith captures the exact SQL query and raw results for debugging
# and evaluation. Failed or unexpected queries will appear as named spans in the
# trace, making it possible to identify data quality issues during the demo.
@traceable(name="SQL: Get Catalog Genres")
def _get_catalog_genres() -> str:
    try:
        conn = get_connection()
        try:
            cursor = conn.execute("SELECT Name FROM Genre ORDER BY Name")
            genres = [row[0] for row in cursor.fetchall()]
        finally:
            conn.close()
    except Exception as exc:
        return f"Error retrieving genres: {exc}"

    if not genres:
        return "No genres found in the catalog."

    return "\n".join(f"- {g}" for g in genres)


@tool
def get_catalog_genres() -> str:
    """Return all genre names available in the store catalog.

    Store-wide: not scoped to any customer.
    Used by: Recommendations agent and Catalog agent — both need the full genre
    list to understand what music is available before making suggestions or
    filtering search results.

    Returns a plain-text list of genre names, one per line, alphabetically sorted.
    """
    return _get_catalog_genres()


# ── Convenience Export ─────────────────────────────────────────────────────────

# All LangChain tool instances, grouped for easy binding to agents.
CUSTOMER_TOOLS = [
    get_customer_invoices,
    get_invoice_line_items,
    get_all_invoice_line_items,
    get_customer_purchase_history_by_genre,
]

CATALOG_TOOLS = [
    search_catalog_by_genre_and_artist,
    search_catalog_by_title,
    get_catalog_genres,
]

ALL_SQL_TOOLS = CUSTOMER_TOOLS + CATALOG_TOOLS
