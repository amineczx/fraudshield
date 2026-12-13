import json
from datetime import datetime, timezone

from generator.clients import ALL_COUNTRIES, build_clients
from generator.transactions import MERCHANTS, TransactionGenerator

NOW = datetime(2026, 1, 15, 14, 30, tzinfo=timezone.utc)
FIELDS = {
    "id", "client_id", "amount", "currency", "merchant", "category",
    "country", "device", "timestamp", "label",
}


def draw(count=5000, seed=7):
    generator = TransactionGenerator(seed=seed)
    return [generator.next(NOW) for _ in range(count)]


def test_clients_are_stable_and_complete():
    clients = build_clients()
    assert clients == build_clients()
    assert len({c.client_id for c in clients}) == 100
    assert all(c.devices and c.average_amount > 0 for c in clients)


def test_transactions_are_valid():
    client_ids = {c.client_id for c in build_clients()}
    transactions = draw()
    assert len({t["id"] for t in transactions}) == len(transactions)
    for tx in transactions:
        assert set(tx) == FIELDS
        assert tx["client_id"] in client_ids
        assert tx["amount"] > 0
        assert tx["merchant"] in MERCHANTS[tx["category"]]
        assert tx["country"] in ALL_COUNTRIES
        assert datetime.fromisoformat(tx["timestamp"]) <= NOW
        assert tx["label"]["is_fraud"] == (tx["label"]["pattern"] is not None)
        json.dumps(tx)


def test_fraud_rate_is_about_two_percent():
    for seed in (1, 2, 3):
        rate = sum(t["label"]["is_fraud"] for t in draw(seed=seed)) / 5000
        assert 0.01 <= rate <= 0.03, (seed, rate)


def test_fraud_patterns_are_recognisable():
    clients = {c.client_id: c for c in build_clients()}
    seen = set()
    for tx in draw(count=30000):
        pattern, client = tx["label"]["pattern"], clients[tx["client_id"]]
        seen.add(pattern)
        if pattern == "high_amount":
            assert tx["amount"] >= client.average_amount * 7.9
        elif pattern == "unusual_country":
            assert tx["country"] != client.country
        elif pattern == "new_device":
            assert tx["device"] not in client.devices
        elif pattern == "night":
            assert 1 <= datetime.fromisoformat(tx["timestamp"]).hour <= 4
        elif pattern == "burst":
            assert tx["amount"] <= 10
    assert seen == {
        None, "high_amount", "unusual_country", "burst",
        "night", "new_device", "risky_category",
    }
