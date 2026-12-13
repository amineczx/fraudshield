"""/alerts and /stats endpoints."""

from datetime import timedelta

import pytest
from sqlalchemy.orm import Session

from app import database, models


def add_scored():
    """Four scored transactions: one true and one false alert, one missed fraud."""
    now = models.utcnow()
    cases = [
        # id, amount, country, flagged, actual
        ("tp", 500, "FR", True, True),
        ("fp", 300, "MA", True, False),
        ("fn", 200, "FR", False, True),
        ("tn", 100, "FR", False, False),
    ]
    with Session(database.get_engine()) as session:
        for position, (tx_id, amount, country, flagged, actual) in enumerate(cases):
            tx = models.Transaction(
                id=tx_id, client_id=f"C000{position}", amount=amount, currency="EUR",
                merchant="Lidl", category="grocery", country=country, device="web",
                timestamp=now, scored_at=now, score=0.9 if flagged else 0.1,
                is_fraud_predicted=flagged, is_fraud_actual=actual, latency_ms=position + 1,
                status="blocked" if flagged else "approved",
                reasons=[{"feature": "amount", "value": amount, "contribution": 1.0,
                          "description": f"amount of {amount}"}],
            )
            if flagged:
                tx.alerts.append(
                    models.Alert(score=0.9, reason=f"amount of {amount}",
                                 created_at=now + timedelta(seconds=position))
                )
            session.add(tx)
        session.commit()


def test_alerts_newest_first_with_their_transaction(client):
    add_scored()
    body = client.get("/alerts").json()

    assert body["total"] == 2
    assert [a["transaction_id"] for a in body["items"]] == ["fp", "tp"]
    first = body["items"][0]
    assert (first["status"], first["country"], first["amount"]) == ("OPEN", "MA", 300)
    assert first["reasons"][0]["description"] == "amount of 300"


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({"country": "FR"}, ["tp"]),
        ({"client_id": "C0001"}, ["fp"]),
        ({"status": "CONFIRMED"}, []),
        ({"min_score": 0.95}, []),
        ({"page": 2, "page_size": 1}, ["tp"]),
    ],
)
def test_alert_filters(client, params, expected):
    add_scored()
    body = client.get("/alerts", params=params).json()
    assert [a["transaction_id"] for a in body["items"]] == expected


def test_change_alert_status(client):
    add_scored()
    alert_id = client.get("/alerts").json()["items"][0]["id"]

    response = client.patch(f"/alerts/{alert_id}", json={"status": "FALSE_POSITIVE"})

    assert response.status_code == 200
    assert response.json()["status"] == "FALSE_POSITIVE"
    assert client.get("/alerts", params={"status": "FALSE_POSITIVE"}).json()["total"] == 1


def test_change_alert_errors(client):
    assert client.patch("/alerts/999", json={"status": "CONFIRMED"}).status_code == 404
    assert client.patch("/alerts/1", json={"status": "closed"}).status_code == 422
    assert client.get("/alerts", params={"status": "open"}).status_code == 422


def test_stats_summary(client):
    add_scored()
    assert client.get("/stats/summary").json() == {
        "total_transactions": 4,
        "total_fraud_predicted": 2,
        "total_alerts": 2,
        "fraud_rate": 0.5,
        "blocked_amount": 800,
        "avg_latency_ms": 2.5,
        "precision": 0.5,
        "recall": 0.5,
        "true_positives": 1,
        "false_positives": 1,
        "false_negatives": 1,
    }


def test_false_positive_releases_the_blocked_amount(client):
    add_scored()
    alert_id = client.get("/alerts", params={"country": "MA"}).json()["items"][0]["id"]
    client.patch(f"/alerts/{alert_id}", json={"status": "FALSE_POSITIVE"})

    assert client.get("/stats/summary").json()["blocked_amount"] == 500


def test_stats_per_minute_and_country(client):
    assert client.get("/stats/timeseries").json() == []
    add_scored()

    series = client.get("/stats/timeseries").json()
    assert [(p["transactions"], p["frauds"]) for p in series] == [(4, 2)]
    countries = client.get("/stats/countries").json()
    assert countries == [
        {"country": "FR", "transactions": 3, "frauds": 1},
        {"country": "MA", "transactions": 1, "frauds": 1},
    ]
