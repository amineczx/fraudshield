"""The scorer with Kafka faked and SQLite in place of PostgreSQL."""

import json
from functools import partial

import pytest
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.orm import Session

from app import models
from app.database import init_db
from ml.features import HistoryStore
from scorer.service import ALERTS_TOPIC, SCORED_TOPIC, Scorer, load_history


class Message:
    def __init__(self, value):
        self._value = value if isinstance(value, (bytes, type(None))) else json.dumps(value)

    def value(self):
        return self._value

    def partition(self):
        return 0

    def offset(self):
        return 0


class Producer:
    def __init__(self, error=None):
        self.sent = []
        self.error = error

    def produce(self, topic, key, value, on_delivery):
        self.sent.append((topic, key, json.loads(value)))
        on_delivery(self.error, None)

    def flush(self, timeout):
        return 0


class Model:
    """Flags amounts above 1000."""

    def __init__(self):
        self.history = HistoryStore()
        self.calls = 0

    def predict(self, tx):
        self.calls += 1
        self.history.process(tx)
        fraud = tx["amount"] > 1000
        return {
            "score": 0.99 if fraud else 0.01,
            "is_fraud": fraud,
            "reasons": [
                {"feature": "amount", "value": tx["amount"], "contribution": 1.0,
                 "description": "large amount"}
            ],
        }


def transaction(tx_id="tx-1", amount=20.0, fraud=False, **changes):
    return {
        "id": tx_id, "client_id": "C0001", "amount": amount, "currency": "EUR",
        "merchant": "Lidl", "category": "grocery", "country": "FR", "device": "web-C0001",
        "timestamp": "2026-12-13T14:30:00+00:00",
        "label": {"is_fraud": fraud, "pattern": None},
        **changes,
    }


@pytest.fixture
def sessions(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'scorer.db'}")
    init_db(engine)
    yield partial(Session, engine)
    engine.dispose()


def test_legitimate_transaction_is_stored_without_alert(sessions):
    producer = Producer()
    result = Scorer(Model(), sessions, producer).process_batch([Message(transaction())])

    assert (result.scored, result.alerts, result.invalid) == (1, 0, 0)
    with sessions() as session:
        row = session.get(models.Transaction, "tx-1")
        assert (row.score, row.status, row.is_fraud_predicted) == (0.01, "approved", False)
        assert row.is_fraud_actual is False
        assert row.latency_ms >= 0 and row.scored_at is not None
        assert row.reasons[0]["description"] == "large amount"
        assert session.scalars(select(models.Alert)).all() == []
    assert [(topic, key) for topic, key, _ in producer.sent] == [(SCORED_TOPIC, "C0001")]
    assert "label" not in producer.sent[0][2]


def test_fraud_creates_an_open_alert(sessions):
    producer = Producer()
    message = Message(transaction(amount=5000, fraud=True))
    result = Scorer(Model(), sessions, producer).process_batch([message])

    assert result.alerts == 1
    with sessions() as session:
        alert = session.scalars(select(models.Alert)).one()
        assert (alert.transaction_id, alert.status, alert.score) == ("tx-1", "OPEN", 0.99)
        assert alert.reason == "large amount"
        assert alert.transaction.status == "blocked"
    assert [topic for topic, _, _ in producer.sent] == [SCORED_TOPIC, ALERTS_TOPIC]


@pytest.mark.parametrize(
    "value",
    [
        b"not json",
        None,
        b"[1, 2]",
        transaction(amount=-5),
        transaction(currency="EURO"),
        transaction(client_id="a\x00b"),
        transaction(timestamp="0001-01-01T00:00:00+01:00"),
    ],
)
def test_invalid_message_is_skipped(sessions, caplog, value):
    messages = [Message(value), Message(transaction("tx-ok"))]
    result = Scorer(Model(), sessions, Producer()).process_batch(messages)

    assert (result.invalid, result.scored) == (1, 1)
    assert "invalid message skipped" in caplog.text


def test_redelivery_does_not_score_twice_but_publishes_again(sessions):
    model, producer = Model(), Producer()
    scorer = Scorer(model, sessions, producer)
    message = Message(transaction(amount=5000))
    scorer.process_batch([message, message])
    result = scorer.process_batch([message])

    assert (result.scored, result.duplicates, model.calls) == (0, 1, 1)
    assert len(producer.sent) == 4  # scored and alert, for each of the two batches
    with sessions() as session:
        assert len(session.scalars(select(models.Alert)).all()) == 1


def test_publication_failure_raises_so_offsets_are_not_committed(sessions):
    scorer = Scorer(Model(), sessions, Producer(error="broker down"))
    with pytest.raises(RuntimeError, match="broker down"):
        scorer.process_batch([Message(transaction())])


def test_history_is_replayed_after_a_restart(sessions):
    Scorer(Model(), sessions, Producer()).process_batch([Message(transaction())])
    model = Model()

    assert load_history(model, sessions) == 1
    assert model.history.clients["C0001"].count == 1


def test_init_db_upgrades_an_older_table(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE transactions (id VARCHAR(36) PRIMARY KEY, "
                                "client_id VARCHAR(20), category VARCHAR(30), "
                                "timestamp DATETIME, status VARCHAR(20))"))
    init_db(engine)
    init_db(engine)  # running it again changes nothing

    columns = {column["name"] for column in inspect(engine).get_columns("transactions")}
    assert {"reasons", "latency_ms", "scored_at", "is_fraud_actual"} <= columns
    engine.dispose()
