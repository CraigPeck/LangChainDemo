"""
database.py — Chinook SQLite database connection and initialisation.

Layer: Foundation (Layer 0). Every agent that queries customer data depends on
this module. It owns three responsibilities:

1. First-run bootstrap: downloads the Chinook SQL script and creates chinook.db
   if the file does not yet exist.
2. Connection factory: get_connection() returns a fresh sqlite3.Connection ready
   for parameterised queries.
3. Schema summary: get_schema_summary() returns a concise, human-readable
   description of the tables relevant to the bot. This string is injected into
   every agent's system prompt so the LLM knows what columns are queryable.

The @traceable decorator on initialise_database() makes it appear as a named
span in LangSmith traces. This is necessary because database init runs OUTSIDE
any LangGraph node — inside a node, tracing is automatic.
"""

import sqlite3
import urllib.request
from pathlib import Path

from langsmith import traceable

from config import DATABASE_PATH

# Canonical URL for the Chinook SQLite seed script.
_CHINOOK_SQL_URL = (
    "https://raw.githubusercontent.com/lerocha/chinook-database/"
    "master/ChinookDatabase/DataSources/Chinook_Sqlite.sql"
)

# Resolve DATABASE_PATH relative to this file so the project works from any cwd.
_DB_PATH = Path(__file__).parent / DATABASE_PATH


@traceable(name="initialise_database")
def initialise_database() -> None:
    """Download the Chinook SQL script and create chinook.db on first run.

    Idempotent: if the database file already exists this function returns
    immediately without touching it. The @traceable decorator causes this
    function to appear as a named span in LangSmith even though it runs outside
    a LangGraph node.
    """
    if _DB_PATH.exists():
        return  # Already initialised; nothing to do.

    print(f"[database] chinook.db not found — downloading seed data from GitHub…")
    with urllib.request.urlopen(_CHINOOK_SQL_URL) as response:
        sql_script = response.read().decode("utf-8")

    conn = sqlite3.connect(str(_DB_PATH))
    try:
        conn.executescript(sql_script)
        conn.commit()
        print(f"[database] chinook.db created at {_DB_PATH}")
    finally:
        conn.close()


def get_connection() -> sqlite3.Connection:
    """Return a sqlite3.Connection to the Chinook database.

    Raises FileNotFoundError if the database has not been initialised yet —
    callers should invoke initialise_database() at application startup before
    using this function.

    Row factory is left as the default (tuple rows) to keep queries lightweight.
    Agents that need dict-like access can set conn.row_factory = sqlite3.Row.
    """
    if not _DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found at {_DB_PATH}. "
            "Call initialise_database() before get_connection()."
        )
    return sqlite3.connect(str(_DB_PATH))


def get_schema_summary() -> str:
    """Return a human-readable summary of Chinook tables relevant to the bot.

    This string is injected into agent system prompts so the LLM knows the
    exact column names and relationships it can query. Only tables actually
    used by the bot are included — the full Chinook schema has additional
    tables (MediaType, Playlist, etc.) that are intentionally omitted to keep
    the prompt concise and reduce hallucinated column names.

    Table coverage:
      Customer      — who the authenticated user is
      Invoice       — order headers (date, billing address, total)
      InvoiceLine   — individual line items linking an invoice to a track
      Track         — song metadata (name, composer, duration, price)
      Album         — album title, links to Artist
      Artist        — artist name
      Genre         — genre name (Rock, Jazz, Blues, etc.)
    """
    return """
Chinook SQLite Schema (bot-relevant tables only)
================================================

Customer(CustomerId PK, FirstName, LastName, Company, Address, City, State,
         Country, PostalCode, Phone, Fax, Email, SupportRepId FK→Employee)

Invoice(InvoiceId PK, CustomerId FK→Customer, InvoiceDate, BillingAddress,
        BillingCity, BillingState, BillingCountry, BillingPostalCode, Total)

InvoiceLine(InvoiceLineId PK, InvoiceId FK→Invoice, TrackId FK→Track,
            UnitPrice, Quantity)

Track(TrackId PK, Name, AlbumId FK→Album, MediaTypeId, GenreId FK→Genre,
      Composer, Milliseconds, Bytes, UnitPrice)

Album(AlbumId PK, Title, ArtistId FK→Artist)

Artist(ArtistId PK, Name)

Genre(GenreId PK, Name)

Key relationships (for JOIN construction):
  Invoice.CustomerId  → Customer.CustomerId
  InvoiceLine.InvoiceId → Invoice.InvoiceId
  InvoiceLine.TrackId   → Track.TrackId
  Track.AlbumId         → Album.AlbumId
  Album.ArtistId        → Artist.ArtistId
  Track.GenreId         → Genre.GenreId
""".strip()
