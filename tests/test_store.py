from __future__ import annotations

from pathlib import Path

from routelab.store import SCHEMA_VERSION, TicketStore


def _create(store: TicketStore, text: str = "where is my card"):
    return store.create_ticket(
        text=text,
        predicted_label="card_arrival",
        confidence=0.9,
        alternatives=[("card_delivery_estimate", 0.05)],
        model_version="lr-test",
    )


def test_ticket_is_still_there_after_reopening(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite3"
    first = TicketStore(path)
    first.migrate()
    ticket = _create(first)

    reopened = TicketStore(path)  # simulates a process restart
    reopened.migrate()
    assert reopened.get_ticket(ticket.id) == ticket


def test_migrate_is_idempotent(tmp_path: Path) -> None:
    store = TicketStore(tmp_path / "db.sqlite3")
    assert store.migrate() == SCHEMA_VERSION
    assert store.migrate() == SCHEMA_VERSION


def test_unknown_ticket_returns_none(tmp_path: Path) -> None:
    store = TicketStore(tmp_path / "db.sqlite3")
    store.migrate()
    assert store.get_ticket("missing") is None
