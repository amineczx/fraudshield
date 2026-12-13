"""Build the labelled offline dataset from the transaction generator."""

import random
from datetime import datetime, timedelta, timezone

import pandas as pd

from generator.transactions import TransactionGenerator
from ml.config import DATASET_SIZE, SEED, data_dir

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
# About 90 days of history for the 100 clients.
MEAN_GAP_SECONDS = 78
BURST_GAP_SECONDS = (5, 60)


def build_dataset(size: int = DATASET_SIZE, seed: int = SEED) -> pd.DataFrame:
    """Return `size` labelled transactions in chronological order."""
    generator = TransactionGenerator(seed=seed)
    clock = random.Random(seed)
    now = START
    rows = []
    for _ in range(size):
        if generator.in_burst:
            now += timedelta(seconds=clock.uniform(*BURST_GAP_SECONDS))
        else:
            now += timedelta(seconds=clock.expovariate(1 / MEAN_GAP_SECONDS))
        tx = generator.next(now)
        label = tx.pop("label")
        rows.append({**tx, **label})
    frame = pd.DataFrame(rows)
    # Night frauds are back-dated, so the generation order is not the time order.
    order = pd.to_datetime(frame["timestamp"], format="ISO8601").sort_values(kind="stable")
    return frame.loc[order.index].reset_index(drop=True)


def main() -> None:
    frame = build_dataset()
    path = data_dir() / "transactions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"{len(frame)} transactions, {frame['is_fraud'].mean():.2%} fraud -> {path}")


if __name__ == "__main__":
    main()
