from __future__ import annotations

from fastapi.testclient import TestClient

from routelab.web import SAMPLE_MESSAGES, humanize_label


def test_index_page_has_labelled_form(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert '<html lang="en">' in page.text
    assert '<label for="text">Message</label>' in page.text
    assert 'id="text" name="text"' in page.text


def test_sample_link_prefills_the_form(client: TestClient) -> None:
    page = client.get("/?sample=2")
    assert SAMPLE_MESSAGES[2] in page.text


def test_form_submission_shows_the_result(client: TestClient) -> None:
    response = client.post("/submit", data={"text": "how do i change my pin"}, follow_redirects=False)
    assert response.status_code == 303
    page = client.get(response.headers["location"])
    assert page.status_code == 200
    assert "Change PIN" in page.text
    assert "how do i change my pin" in page.text


def test_form_rejects_blank_message_with_accessible_error(client: TestClient) -> None:
    page = client.post("/submit", data={"text": "   "})
    assert page.status_code == 400
    assert 'role="alert"' in page.text
    assert 'aria-invalid="true"' in page.text


def test_unknown_ticket_page_is_html(client: TestClient) -> None:
    page = client.get("/tickets/00000000-0000-4000-8000-000000000000")
    assert page.status_code == 404
    assert page.headers["content-type"].startswith("text/html")


def test_humanize_label() -> None:
    assert humanize_label("card_arrival") == "Card arrival"
    assert humanize_label("Refund_not_showing_up") == "Refund not showing up"
    assert humanize_label("reverted_card_payment?") == "Reverted card payment"
    assert humanize_label("atm_support") == "ATM support"
