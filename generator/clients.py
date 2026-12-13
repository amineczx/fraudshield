"""Stable population of synthetic bank clients."""

import random
from dataclasses import dataclass

CURRENCIES = {
    "FR": "EUR", "ES": "EUR", "DE": "EUR", "IT": "EUR", "BE": "EUR",
    "MA": "MAD", "GB": "GBP", "US": "USD", "CA": "CAD",
}
HOME_COUNTRIES = list(CURRENCIES)
ALL_COUNTRIES = HOME_COUNTRIES + ["BR", "CN", "RU", "NG", "VN", "TR", "AE"]
DEVICE_KINDS = ["iphone", "android", "web", "pos_card", "tablet"]


@dataclass(frozen=True)
class Client:
    client_id: str
    country: str
    currency: str
    average_amount: float
    devices: tuple[str, ...]


def build_clients(count: int = 100, seed: int = 42) -> list[Client]:
    """The same seed always yields the same clients, so history stays coherent."""
    rng = random.Random(seed)
    clients = []
    for number in range(1, count + 1):
        client_id = f"C{number:04d}"
        country = rng.choice(HOME_COUNTRIES)
        devices = tuple(
            f"{kind}-{client_id}" for kind in rng.sample(DEVICE_KINDS, rng.randint(1, 3))
        )
        clients.append(
            Client(
                client_id=client_id,
                country=country,
                currency=CURRENCIES[country],
                average_amount=round(rng.uniform(15, 150), 2),
                devices=devices,
            )
        )
    return clients
