"""Features shared by training and real-time scoring.

A transaction is described from itself and from what its client did before it.
Both paths call `HistoryStore.process`, so they cannot drift apart.
"""

import math
from bisect import bisect_right, insort
from collections import Counter
from datetime import datetime, timezone

from generator.transactions import MERCHANTS, RISKY_CATEGORIES

CATEGORIES = list(MERCHANTS)
FEATURES = [
    "amount",
    "log_amount",
    "amount_ratio",
    "hour",
    "is_night",
    "day_of_week",
    "foreign_country",
    "new_device",
    "tx_count_10m",
    "tx_count_1h",
    "category_code",
    "risky_category",
]
NIGHT_HOURS = range(0, 6)
# Night frauds arrive up to a day late, so keep more than one hour of timestamps.
RETENTION_SECONDS = 25 * 3600


def parse_timestamp(value: str | datetime) -> datetime:
    """Return an aware UTC datetime. Naive values are taken as UTC."""
    moment = datetime.fromisoformat(value) if isinstance(value, str) else value
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


class ClientHistory:
    def __init__(self) -> None:
        self.count = 0
        self.total_amount = 0.0
        self.countries: Counter[str] = Counter()
        self.devices: set[str] = set()
        self.recent: list[float] = []

    def count_within(self, moment: float, seconds: int) -> int:
        """Number of earlier transactions in the `seconds` leading to `moment`."""
        return bisect_right(self.recent, moment) - bisect_right(self.recent, moment - seconds)

    def add(self, amount: float, country: str, device: str, moment: float) -> None:
        self.count += 1
        self.total_amount += amount
        self.countries[country] += 1
        self.devices.add(device)
        insort(self.recent, moment)
        del self.recent[: bisect_right(self.recent, self.recent[-1] - RETENTION_SECONDS)]


class HistoryStore:
    """In-memory history of every client."""

    def __init__(self) -> None:
        self.clients: dict[str, ClientHistory] = {}

    def features(self, tx: dict) -> dict[str, float]:
        """Features of a transaction, without recording it."""
        history = self.clients.get(tx["client_id"]) or ClientHistory()
        amount = float(tx["amount"])
        moment = parse_timestamp(tx["timestamp"])
        # An unknown client has no habits yet: nothing is unusual for them.
        average = history.total_amount / history.count if history.count else amount
        usual = history.countries.most_common(1)[0][0] if history.count else tx["country"]
        return {
            "amount": amount,
            "log_amount": math.log1p(amount),
            "amount_ratio": amount / average,
            "hour": moment.hour,
            "is_night": int(moment.hour in NIGHT_HOURS),
            "day_of_week": moment.weekday(),
            "foreign_country": int(tx["country"] != usual),
            "new_device": int(history.count > 0 and tx["device"] not in history.devices),
            "tx_count_10m": history.count_within(moment.timestamp(), 600),
            "tx_count_1h": history.count_within(moment.timestamp(), 3600),
            "category_code": CATEGORIES.index(tx["category"]),
            "risky_category": int(tx["category"] in RISKY_CATEGORIES),
        }

    def add(self, tx: dict) -> None:
        history = self.clients.setdefault(tx["client_id"], ClientHistory())
        history.add(
            float(tx["amount"]),
            tx["country"],
            tx["device"],
            parse_timestamp(tx["timestamp"]).timestamp(),
        )

    def process(self, tx: dict) -> dict[str, float]:
        """Compute the features of a transaction, then record it."""
        features = self.features(tx)
        self.add(tx)
        return features

    def to_profiles(self) -> dict:
        """Long-term habits only: recent activity is stale once saved."""
        return {
            client_id: {
                "count": h.count,
                "total_amount": h.total_amount,
                "countries": dict(h.countries),
                "devices": sorted(h.devices),
            }
            for client_id, h in self.clients.items()
        }

    @classmethod
    def from_profiles(cls, profiles: dict) -> "HistoryStore":
        store = cls()
        for client_id, profile in profiles.items():
            history = store.clients[client_id] = ClientHistory()
            history.count = profile["count"]
            history.total_amount = profile["total_amount"]
            history.countries = Counter(profile["countries"])
            history.devices = set(profile["devices"])
        return store
