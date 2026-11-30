"""SQLite persistence for tickets.

Design notes
------------
* One short-lived connection per operation. SQLite connections are cheap, and
  this avoids sharing a connection between the threads FastAPI uses for
  synchronous endpoints.
* WAL journal mode lets readers continue while one writer commits.
* The schema is versioned with ``PRAGMA user_version`` and upgraded by the
  numbered migrations below, so an existing database keeps its data when the
  code adds new columns or tables.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

MIGRATIONS: tuple[str, ...] = (
    # 1: tickets created by the classifier
    """
    CREATE TABLE tickets (
        id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        text TEXT NOT NULL,
        predicted_label TEXT NOT NULL,
        confidence REAL NOT NULL,
        alternatives TEXT NOT NULL,
        model_version TEXT NOT NULL
    );
    CREATE INDEX tickets_created_at ON tickets (created_at);
    """,
)

SCHEMA_VERSION = len(MIGRATIONS)


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


@dataclass(frozen=True)
class Ticket:
    id: str
    created_at: str
    text: str
    predicted_label: str
    confidence: float
    alternatives: list[tuple[str, float]]
    model_version: str


def _row_to_ticket(row: sqlite3.Row) -> Ticket:
    return Ticket(
        id=row["id"],
        created_at=row["created_at"],
        text=row["text"],
        predicted_label=row["predicted_label"],
        confidence=row["confidence"],
        alternatives=[(label, score) for label, score in json.loads(row["alternatives"])],
        model_version=row["model_version"],
    )


class TicketStore:
    def __init__(self, path: Path):
        self.path = Path(path)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=5.0, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA synchronous = NORMAL")
            yield conn
        finally:
            conn.close()

    def migrate(self) -> int:
        """Create or upgrade the schema. Returns the resulting schema version."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            current = conn.execute("PRAGMA user_version").fetchone()[0]
            if current > SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database schema version {current} is newer than this code "
                    f"supports ({SCHEMA_VERSION})."
                )
            for version in range(current + 1, SCHEMA_VERSION + 1):
                script = MIGRATIONS[version - 1]
                conn.executescript(
                    f"BEGIN IMMEDIATE;\n{script}\nPRAGMA user_version = {version};\nCOMMIT;"
                )
            return conn.execute("PRAGMA user_version").fetchone()[0]

    def ping(self) -> int:
        with self.connect() as conn:
            return conn.execute("PRAGMA user_version").fetchone()[0]

    def create_ticket(
        self,
        *,
        text: str,
        predicted_label: str,
        confidence: float,
        alternatives: list[tuple[str, float]],
        model_version: str,
    ) -> Ticket:
        ticket = Ticket(
            id=str(uuid.uuid4()),
            created_at=utc_now(),
            text=text,
            predicted_label=predicted_label,
            confidence=confidence,
            alternatives=alternatives,
            model_version=model_version,
        )
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO tickets
                    (id, created_at, text, predicted_label, confidence, alternatives, model_version)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket.id,
                    ticket.created_at,
                    ticket.text,
                    ticket.predicted_label,
                    ticket.confidence,
                    json.dumps(ticket.alternatives),
                    ticket.model_version,
                ),
            )
        return ticket

    def get_ticket(self, ticket_id: str) -> Ticket | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        return _row_to_ticket(row) if row else None

    def recent_tickets(self, limit: int = 10) -> list[Ticket]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tickets ORDER BY created_at DESC, id LIMIT ?", (limit,)
            ).fetchall()
        return [_row_to_ticket(row) for row in rows]
