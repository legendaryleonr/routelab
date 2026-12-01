"""Application logic shared by the JSON API and the HTML pages."""

from __future__ import annotations

from fastapi import Request

from routelab.bundle import ModelBundle
from routelab.errors import AppError
from routelab.settings import Settings
from routelab.store import Ticket, TicketStore


class RouteLabService:
    def __init__(self, bundle: ModelBundle, store: TicketStore, settings: Settings):
        self.bundle = bundle
        self.store = store
        self.settings = settings

    def submit(self, text: str) -> Ticket:
        """Classify a validated message and store the result."""
        prediction = self.bundle.predict(text, top_k=self.settings.top_k)
        return self.store.create_ticket(
            text=text,
            predicted_label=prediction.label,
            confidence=prediction.confidence,
            alternatives=prediction.alternatives,
            model_version=self.bundle.model_version,
        )

    def get_ticket(self, ticket_id: str) -> Ticket:
        ticket = self.store.get_ticket(ticket_id)
        if ticket is None:
            raise AppError(404, "not_found", "Ticket not found.")
        return ticket


def get_service(request: Request) -> RouteLabService:
    return request.app.state.service
