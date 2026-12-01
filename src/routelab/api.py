"""JSON API routes."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Response

from routelab.schemas import MessageIn, TicketOut
from routelab.service import RouteLabService, get_service

router = APIRouter(prefix="/api/v1", tags=["messages"])
health_router = APIRouter(tags=["health"])

ServiceDep = Annotated[RouteLabService, Depends(get_service)]


@router.post("/messages", status_code=201, response_model=TicketOut)
def submit_message(payload: MessageIn, response: Response, service: ServiceDep) -> TicketOut:
    """Classify a message and store it as a ticket."""
    ticket = service.submit(payload.text)
    response.headers["Location"] = f"/api/v1/tickets/{ticket.id}"
    return TicketOut.from_ticket(ticket)


@router.get("/tickets/{ticket_id}", response_model=TicketOut)
def get_ticket(ticket_id: uuid.UUID, service: ServiceDep) -> TicketOut:
    return TicketOut.from_ticket(service.get_ticket(str(ticket_id)))


@health_router.get("/healthz")
def healthz() -> dict[str, str]:
    """Liveness: the process is up and serving requests."""
    return {"status": "ok"}
