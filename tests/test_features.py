import math

import pytest

from ml.features import CATEGORIES, FEATURES, HistoryStore


def tx(timestamp="2026-01-05T14:00:00+00:00", **changes):
    return {
        "client_id": "C0001", "amount": 50.0, "category": "grocery",
        "country": "FR", "device": "web-1", "timestamp": timestamp, **changes,
    }


def test_first_transaction_has_nothing_unusual():
    features = HistoryStore().process(tx())
    assert list(features) == FEATURES
    assert features["amount"] == 50
    assert features["log_amount"] == pytest.approx(math.log(51))
    assert features["amount_ratio"] == 1
    assert (features["hour"], features["is_night"], features["day_of_week"]) == (14, 0, 0)
    assert features["foreign_country"] == features["new_device"] == 0
    assert features["tx_count_10m"] == features["tx_count_1h"] == 0
    assert features["category_code"] == CATEGORIES.index("grocery")
    assert features["risky_category"] == 0


def test_compared_with_the_client_habits():
    store = HistoryStore()
    store.process(tx(amount=40))
    store.process(tx(amount=60))
    features = store.process(
        tx("2026-01-06T02:30:00+00:00", amount=500, category="crypto", country="BR", device="x")
    )
    assert features["amount_ratio"] == 10
    assert features["is_night"] == 1
    assert features["foreign_country"] == features["new_device"] == 1
    assert features["risky_category"] == 1


def test_velocity_windows_only_count_the_past():
    store = HistoryStore()
    for time in ("12:00:00", "13:30:00", "13:55:00", "14:05:00"):
        store.add(tx(f"2026-01-05T{time}+00:00"))
    features = store.features(tx())  # at 14:00
    assert features["tx_count_10m"] == 1
    assert features["tx_count_1h"] == 2


def test_timestamps_are_read_in_utc():
    assert HistoryStore().features(tx("2026-01-05T03:00:00+02:00"))["hour"] == 1


def test_clients_do_not_share_history():
    store = HistoryStore()
    store.add(tx())
    assert store.features(tx(client_id="C0002"))["tx_count_10m"] == 0


def test_profiles_keep_habits():
    store = HistoryStore()
    store.add(tx())
    restored = HistoryStore.from_profiles(store.to_profiles())
    features = restored.features(tx(amount=100, device="x", country="BR"))
    assert features["amount_ratio"] == 2
    assert features["new_device"] == features["foreign_country"] == 1
