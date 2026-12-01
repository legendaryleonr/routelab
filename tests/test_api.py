from __future__ import annotations

from fastapi.testclient import TestClient

from routelab.app import create_app
from routelab.bundle import load_bundle
from routelab.schemas import MAX_TEXT_CHARS
from routelab.settings import Settings


def test_submit_classifies_and_stores_message(client: TestClient, settings: Settings) -> None:
    response = client.post("/api/v1/messages", json={"text": "  How do I change my PIN?  "})
    assert response.status_code == 201
    body = response.json()
    assert response.headers["location"] == f"/api/v1/tickets/{body['id']}"
    assert body["text"] == "How do I change my PIN?"
    assert body["prediction"]["label"] == "change_pin"
    assert len(body["prediction"]["alternatives"]) == 2
    assert body["model_version"] == load_bundle(settings.model_dir).model_version


def test_ticket_can_be_fetched(client: TestClient) -> None:
    created = client.post("/api/v1/messages", json={"text": "i want a refund"}).json()
    fetched = client.get(f"/api/v1/tickets/{created['id']}")
    assert fetched.status_code == 200
    assert fetched.json() == created


def test_ticket_survives_app_restart(settings: Settings) -> None:
    with TestClient(create_app(settings)) as first:
        ticket_id = first.post("/api/v1/messages", json={"text": "where is my card"}).json()["id"]
    with TestClient(create_app(settings)) as second:
        assert second.get(f"/api/v1/tickets/{ticket_id}").status_code == 200


def test_unknown_ticket_returns_error_envelope(client: TestClient) -> None:
    response = client.get("/api/v1/tickets/00000000-0000-4000-8000-000000000000")
    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "not_found", "message": "Ticket not found.", "details": None}
    }


def test_malformed_ticket_id_is_rejected(client: TestClient) -> None:
    response = client.get("/api/v1/tickets/not-a-uuid")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_blank_messages_are_rejected(client: TestClient) -> None:
    for text in ["", "   ", "\n\t"]:
        response = client.post("/api/v1/messages", json={"text": text})
        assert response.status_code == 422, text
        assert response.json()["error"]["code"] == "validation_error"


def test_message_length_is_bounded(client: TestClient) -> None:
    ok = client.post("/api/v1/messages", json={"text": "a" * MAX_TEXT_CHARS})
    assert ok.status_code == 201
    too_long = client.post("/api/v1/messages", json={"text": "a" * (MAX_TEXT_CHARS + 1)})
    assert too_long.status_code == 422


def test_validation_errors_do_not_echo_the_message(client: TestClient) -> None:
    secret = "x" * (MAX_TEXT_CHARS + 1)
    response = client.post("/api/v1/messages", json={"text": secret})
    assert secret not in response.text


def test_control_characters_and_unknown_fields_are_rejected(client: TestClient) -> None:
    assert client.post("/api/v1/messages", json={"text": "hi\x00there"}).status_code == 422
    assert client.post("/api/v1/messages", json={"text": "hi", "extra": 1}).status_code == 422
    assert client.post("/api/v1/messages", json={"message": "hi"}).status_code == 422


def test_healthz(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
