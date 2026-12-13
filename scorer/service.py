"""Score a batch of Kafka messages, store it, then publish the results."""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app import models
from ml.features import parse_timestamp
from ml.model import FraudModel
from scorer.schemas import TransactionMessage

logger = logging.getLogger("scorer")

SCORED_TOPIC = "scored-transactions"
ALERTS_TOPIC = "fraud-alerts"


@dataclass
class BatchResult:
    messages: int = 0
    scored: int = 0
    alerts: int = 0
    duplicates: int = 0
    invalid: int = 0
    latency_ms: float = 0.0  # average over the scored transactions


def payload_of(row: models.Transaction) -> dict:
    """The message published for a scored transaction."""
    return {
        "id": row.id,
        "client_id": row.client_id,
        "amount": float(row.amount),
        "currency": row.currency,
        "merchant": row.merchant,
        "category": row.category,
        "country": row.country,
        "device": row.device,
        "timestamp": parse_timestamp(row.timestamp).isoformat(),
        "score": row.score,
        "decision": "fraud" if row.is_fraud_predicted else "legitimate",
        "reasons": row.reasons,
        "latency_ms": row.latency_ms,
    }


def load_history(model: FraudModel, sessions: Callable[[], Session]) -> int:
    """Replay the stored transactions, so that a restart does not forget them."""
    tx = models.Transaction
    query = select(tx.client_id, tx.amount, tx.country, tx.device, tx.timestamp).where(
        tx.scored_at.is_not(None)
    )
    count = 0
    with sessions() as session:
        for row in session.execute(query.execution_options(yield_per=1000)):
            model.history.add(row._asdict())
            count += 1
    return count


class Scorer:
    def __init__(self, model: FraudModel, sessions: Callable[[], Session], producer):
        self.model = model
        self.sessions = sessions
        self.producer = producer
        self._delivery_errors: list[str] = []

    def process_batch(self, messages: list) -> BatchResult:
        """Score, write to the database and publish. The caller commits offsets after.

        A bad message is logged and skipped. A database or Kafka failure raises,
        so that the offsets are not committed and the batch is read again.
        """
        result = BatchResult(messages=len(messages))
        rows: dict[str, models.Transaction] = {}
        latencies = []
        with self.sessions() as session:
            for message in messages:
                try:
                    tx = TransactionMessage.model_validate(json.loads(message.value()))
                    if tx.id in rows:
                        result.duplicates += 1
                        continue
                    stored = session.get(models.Transaction, tx.id)
                    if stored is not None:
                        # Read again after a crash: publish again, do not score twice
                        result.duplicates += 1
                        rows[tx.id] = stored
                        continue
                    row, latency = self._score(tx)
                except (ValueError, TypeError, OverflowError) as error:
                    result.invalid += 1
                    logger.warning(
                        "invalid message skipped (partition %s, offset %s): %s",
                        message.partition(),
                        message.offset(),
                        " ".join(str(error).split())[:200],
                    )
                    continue
                session.add(row)
                rows[row.id] = row
                latencies.append(latency)
                result.scored += 1
                result.alerts += row.is_fraud_predicted
            # Built before the commit, which would make SQLAlchemy reload each row
            published = [(row.client_id, payload_of(row)) for row in rows.values()]
            session.commit()
        self._publish(published)
        if latencies:
            result.latency_ms = sum(latencies) / len(latencies)
        return result

    def _score(self, tx: TransactionMessage) -> tuple[models.Transaction, float]:
        data = tx.model_dump(exclude={"label"})
        data["timestamp"] = parse_timestamp(tx.timestamp)
        start = time.perf_counter()
        prediction = self.model.predict(data)
        latency = (time.perf_counter() - start) * 1000

        fraud = prediction["is_fraud"]
        now = models.utcnow()
        row = models.Transaction(
            **data,
            score=prediction["score"],
            is_fraud_predicted=fraud,
            status="blocked" if fraud else "approved",
            reasons=prediction["reasons"],
            latency_ms=latency,
            scored_at=now,
            is_fraud_actual=tx.label.is_fraud if tx.label else None,
        )
        if fraud:
            reason = "; ".join(r["description"] for r in prediction["reasons"])
            row.alerts.append(
                models.Alert(score=prediction["score"], reason=reason[:255], created_at=now)
            )
        return row, latency

    def _publish(self, published: list[tuple[str, dict]]) -> None:
        self._delivery_errors.clear()
        for key, payload in published:
            value = json.dumps(payload)
            topics = [SCORED_TOPIC]
            if payload["decision"] == "fraud":
                topics.append(ALERTS_TOPIC)
            for topic in topics:
                self.producer.produce(topic, key=key, value=value, on_delivery=self._delivered)
        remaining = self.producer.flush(30)
        if remaining or self._delivery_errors:
            raise RuntimeError(
                f"publication failed: {remaining} pending, {self._delivery_errors[:1]}"
            )

    def _delivered(self, error, message) -> None:
        if error is not None:
            self._delivery_errors.append(str(error))
