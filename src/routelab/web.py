"""Server-rendered HTML pages. They work without JavaScript."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from routelab.schemas import MAX_TEXT_CHARS, clean_message_text
from routelab.service import RouteLabService, get_service

PACKAGE_DIR = Path(__file__).parent
TEMPLATES_DIR = PACKAGE_DIR / "templates"
STATIC_DIR = PACKAGE_DIR / "static"

templates = Jinja2Templates(directory=TEMPLATES_DIR)
router = APIRouter(include_in_schema=False)
ServiceDep = Annotated[RouteLabService, Depends(get_service)]

# Synthetic messages written for demos. They are not taken from any dataset.
SAMPLE_MESSAGES: tuple[str, ...] = (
    "My new card still hasn't arrived and it has been two weeks.",
    "I was charged twice for the same coffee this morning.",
    "How do I change the PIN on my card?",
    "Why is there an extra fee on my statement after I paid in euros?",
    "I want to close my account.",
    "What will the weather be like in Toronto tomorrow?",
)

_LABEL_OVERRIDES = {
    "apple_pay_or_google_pay": "Apple Pay or Google Pay",
    "atm_support": "ATM support",
    "change_pin": "Change PIN",
    "pin_blocked": "PIN blocked",
    "visa_or_mastercard": "Visa or Mastercard",
}


def humanize_label(label: str) -> str:
    """Turn a dataset label such as ``card_arrival`` into ``Card arrival``."""
    if label in _LABEL_OVERRIDES:
        return _LABEL_OVERRIDES[label]
    words = label.strip("?").replace("_", " ").lower()
    return words[:1].upper() + words[1:]


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


templates.env.filters["humanize"] = humanize_label
templates.env.filters["percent"] = percent


def render_error(request: Request, status: int, message: str, headers=None) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "error.html",
        {"status": status, "message": message},
        status_code=status,
        headers=headers,
    )


@router.get("/", response_class=HTMLResponse)
def index(request: Request, sample: int | None = None) -> HTMLResponse:
    text = ""
    if sample is not None and 0 <= sample < len(SAMPLE_MESSAGES):
        text = SAMPLE_MESSAGES[sample]
    return templates.TemplateResponse(
        request,
        "index.html",
        {"text": text, "samples": SAMPLE_MESSAGES, "max_chars": MAX_TEXT_CHARS, "error": None},
    )


@router.post("/submit")
def submit(request: Request, service: ServiceDep, text: Annotated[str, Form()] = ""):
    try:
        cleaned = clean_message_text(text)
    except ValueError as exc:
        return templates.TemplateResponse(
            request,
            "index.html",
            {"text": text, "samples": SAMPLE_MESSAGES, "max_chars": MAX_TEXT_CHARS,
             "error": str(exc)},
            status_code=400,
        )
    ticket = service.submit(cleaned)
    return RedirectResponse(url=f"/tickets/{ticket.id}", status_code=303)


@router.get("/tickets/{ticket_id}", response_class=HTMLResponse)
def ticket_page(request: Request, ticket_id: uuid.UUID, service: ServiceDep) -> HTMLResponse:
    ticket = service.get_ticket(str(ticket_id))
    return templates.TemplateResponse(request, "ticket.html", {"ticket": ticket})
