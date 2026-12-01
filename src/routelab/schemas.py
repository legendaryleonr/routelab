"""Request and response models for the JSON API."""

from __future__ import annotations

import unicodedata

from pydantic import BaseModel, ConfigDict, Field, field_validator

from routelab.store import Ticket

MAX_TEXT_CHARS = 1000
_ALLOWED_CONTROL_CHARS = {"\n", "\r", "\t"}


def clean_message_text(value: str) -> str:
    """Validate and normalise a submitted message.

    Used by both the JSON API and the HTML form so they accept exactly the
    same input. Raises ``ValueError`` with a user-facing message.
    """
    text = value.strip()
    if not text:
        raise ValueError("Message must contain at least one non-whitespace character.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Message must be at most {MAX_TEXT_CHARS} characters.")
    for char in text:
        if unicodedata.category(char) == "Cc" and char not in _ALLOWED_CONTROL_CHARS:
            raise ValueError("Message must not contain control characters.")
    return text


class MessageIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        min_length=1,
        max_length=MAX_TEXT_CHARS,
        description="The customer's message. Leading and trailing whitespace is removed.",
        examples=["My card still hasn't arrived after two weeks."],
    )

    @field_validator("text")
    @classmethod
    def _clean(cls, value: str) -> str:
        return clean_message_text(value)


class Alternative(BaseModel):
    label: str
    confidence: float


class PredictionOut(BaseModel):
    label: str
    confidence: float = Field(
        description="Highest softmax score from the classifier (0-1). A ranking score, "
        "not a calibrated probability."
    )
    alternatives: list[Alternative]


class TicketOut(BaseModel):
    id: str
    created_at: str
    text: str
    prediction: PredictionOut
    model_version: str

    @classmethod
    def from_ticket(cls, ticket: Ticket) -> TicketOut:
        return cls(
            id=ticket.id,
            created_at=ticket.created_at,
            text=ticket.text,
            prediction=PredictionOut(
                label=ticket.predicted_label,
                confidence=round(ticket.confidence, 6),
                alternatives=[
                    Alternative(label=label, confidence=round(score, 6))
                    for label, score in ticket.alternatives
                ],
            ),
            model_version=ticket.model_version,
        )
