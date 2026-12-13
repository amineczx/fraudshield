"""Synthetic transactions with recognisable fraud patterns.

Each message holds the transaction fields plus a separate "label" object with the
ground truth, which must never be used as a model input.
"""

import random
import uuid
from collections import deque
from datetime import datetime, timedelta, timezone

from generator.clients import ALL_COUNTRIES, Client, build_clients

MERCHANTS = {
    "grocery": ["Carrefour", "Lidl", "Marjane", "Aldi", "Tesco"],
    "restaurant": ["McDonald's", "Cafe Central", "Pizza Roma", "Sushi Bar"],
    "transport": ["Uber", "SNCF", "Metro", "Taxi Co"],
    "fuel": ["TotalEnergies", "Shell", "BP"],
    "clothing": ["Zara", "H&M", "Decathlon"],
    "health": ["City Pharmacy", "Dental Clinic"],
    "entertainment": ["Netflix", "Spotify", "Cinema Rex"],
    "utilities": ["Power Co", "Water Co", "Telecom One"],
    "electronics": ["TechStore", "Gadget Hub"],
    "gambling": ["LuckyBet", "Casino Online"],
    "crypto": ["CoinSwap", "BitMarket"],
    "gift_cards": ["GiftCard Express", "Voucher Point"],
    "money_transfer": ["QuickSend", "CashWire"],
}
RISKY_CATEGORIES = ["electronics", "gambling", "crypto", "gift_cards", "money_transfer"]
USUAL_CATEGORIES = [c for c in MERCHANTS if c not in RISKY_CATEGORIES]

# Relative weight of each fraud pattern. A burst produces several transactions,
# so it is started less often than the others.
PATTERN_WEIGHTS = {
    "high_amount": 1.0,
    "unusual_country": 1.0,
    "burst": 0.3,
    "night": 1.0,
    "new_device": 1.0,
    "risky_category": 1.0,
}
BURST_SIZE = (4, 8)


class TransactionGenerator:
    def __init__(
        self,
        clients: list[Client] | None = None,
        fraud_rate: float = 0.02,
        seed: int | None = None,
    ):
        self.clients = clients or build_clients()
        self.rng = random.Random(seed)
        self._burst: deque[Client] = deque()
        # Probability of starting a fraud event so that the share of fraudulent
        # transactions matches fraud_rate despite multi-transaction bursts.
        total = sum(PATTERN_WEIGHTS.values())
        burst_share = PATTERN_WEIGHTS["burst"] / total
        mean_length = 1 - burst_share + burst_share * sum(BURST_SIZE) / 2
        self._event_probability = fraud_rate / (mean_length * (1 - fraud_rate) + fraud_rate)

    @property
    def in_burst(self) -> bool:
        """True while the transactions of a started burst are still pending."""
        return bool(self._burst)

    def next(self, now: datetime | None = None) -> dict:
        now = now or datetime.now(timezone.utc)
        if self._burst:
            return self._burst_transaction(self._burst.popleft(), now)

        client = self.rng.choice(self.clients)
        if self.rng.random() >= self._event_probability:
            return self._message(self._normal(client, now), None)

        pattern = self.rng.choices(
            list(PATTERN_WEIGHTS), weights=list(PATTERN_WEIGHTS.values())
        )[0]
        if pattern == "burst":
            self._burst.extend([client] * (self.rng.randint(*BURST_SIZE) - 1))
            return self._burst_transaction(client, now)
        return self._message(self._fraud(client, now, pattern), pattern)

    def _normal(self, client: Client, now: datetime) -> dict:
        rng = self.rng
        # A little noise so that no single feature gives fraud away.
        category = rng.choice(RISKY_CATEGORIES if rng.random() < 0.03 else USUAL_CATEGORIES)
        country = client.country
        if rng.random() < 0.01:
            country = self._foreign_country(client)
        device = rng.choice(client.devices)
        if rng.random() < 0.01:
            device = self._new_device()
        amount = client.average_amount * rng.lognormvariate(-0.15, 0.55)
        if rng.random() < 0.01:
            amount *= rng.uniform(3, 6)
        return {
            "id": str(uuid.UUID(int=rng.getrandbits(128), version=4)),
            "client_id": client.client_id,
            "amount": round(max(amount, 1.0), 2),
            "currency": client.currency,
            "merchant": rng.choice(MERCHANTS[category]),
            "category": category,
            "country": country,
            "device": device,
            "timestamp": now,
        }

    def _fraud(self, client: Client, now: datetime, pattern: str) -> dict:
        rng = self.rng
        tx = self._normal(client, now)
        if pattern == "high_amount":
            tx["amount"] = round(client.average_amount * rng.uniform(8, 30), 2)
        elif pattern == "unusual_country":
            tx["country"] = self._foreign_country(client)
            tx["amount"] = round(client.average_amount * rng.uniform(1.5, 5), 2)
        elif pattern == "night":
            night = now.replace(hour=rng.randint(1, 4), minute=rng.randrange(60))
            tx["timestamp"] = night if night <= now else night - timedelta(days=1)
            tx["amount"] = round(client.average_amount * rng.uniform(2, 6), 2)
        elif pattern == "new_device":
            tx["device"] = self._new_device()
            tx["amount"] = round(client.average_amount * rng.uniform(2, 6), 2)
        elif pattern == "risky_category":
            category = rng.choice(RISKY_CATEGORIES)
            tx["category"] = category
            tx["merchant"] = rng.choice(MERCHANTS[category])
            tx["amount"] = round(client.average_amount * rng.uniform(3, 8), 2)
        return tx

    def _burst_transaction(self, client: Client, now: datetime) -> dict:
        tx = self._normal(client, now)
        tx["amount"] = round(self.rng.uniform(1, 10), 2)
        return self._message(tx, "burst")

    def _foreign_country(self, client: Client) -> str:
        return self.rng.choice([c for c in ALL_COUNTRIES if c != client.country])

    def _new_device(self) -> str:
        return f"unknown-{self.rng.getrandbits(32):08x}"

    @staticmethod
    def _message(tx: dict, pattern: str | None) -> dict:
        tx["timestamp"] = tx["timestamp"].isoformat()
        tx["label"] = {"is_fraud": pattern is not None, "pattern": pattern}
        return tx
