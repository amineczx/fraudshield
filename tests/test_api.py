from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy.orm import Session

from app import database, health, models


def add_transactions(count=25):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    with Session(database.get_engine()) as session:
        session.add_all(
            models.Transaction(
                id=f"tx-{i:02d}",
                client_id="C0001" if i % 5 == 0 else "C0002",
                amount=10 + i,
                currency="EUR",
                merchant="Lidl",
                category="grocery",
                country="FR",
                device="web-C0001",
                timestamp=start + timedelta(minutes=i),
            )
            for i in range(count)
        )
        session.commit()


@pytest.mark.parametrize(
    ("database_ok", "kafka_ok", "code"),
    [(True, True, 200), (False, True, 503), (True, False, 503)],
)
def test_health(client, monkeypatch, database_ok, kafka_ok, code):
    monkeypatch.setattr(health, "check_database", lambda: database_ok)
    monkeypatch.setattr(health, "check_kafka", lambda: kafka_ok)
    response = client.get("/health")
    assert response.status_code == code
    assert response.json() == {
        "status": "ok" if code == 200 else "error",
        "database": "ok" if database_ok else "error",
        "kafka": "ok" if kafka_ok else "error",
    }


def test_database_check_on_sqlite(client):
    assert health.check_database()


def test_transactions_empty(client):
    body = client.get("/transactions").json()
    assert body == {"items": [], "total": 0, "page": 1, "page_size": 20}


def test_transactions_pagination_newest_first(client):
    add_transactions()
    body = client.get("/transactions", params={"page": 3, "page_size": 10}).json()
    assert body["total"] == 25
    assert [t["id"] for t in body["items"]] == [f"tx-{i:02d}" for i in (4, 3, 2, 1, 0)]
    assert body["items"][0]["status"] == "pending"
    assert body["items"][0]["score"] is None


def test_transactions_filters(client):
    add_transactions()
    params = {"client_id": "C0001", "min_amount": 15, "max_amount": 25}
    body = client.get("/transactions", params=params).json()
    assert [t["id"] for t in body["items"]] == ["tx-15", "tx-10", "tx-05"]


def test_transactions_rejects_bad_page_size(client):
    assert client.get("/transactions", params={"page_size": 1000}).status_code == 422


def test_stats_summary_is_zero(client):
    assert set(client.get("/stats/summary").json().values()) == {0}
