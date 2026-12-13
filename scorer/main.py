"""Consume transactions from Kafka and score them in real time."""

import logging
import os
import signal
import threading
from functools import partial
from pathlib import Path

from confluent_kafka import Consumer, KafkaException, Producer
from sqlalchemy.orm import Session

from app.config import kafka_bootstrap_servers
from app.database import get_engine, init_db
from ml.config import model_dir
from ml.model import FraudModel
from scorer.service import Scorer, load_history

logger = logging.getLogger("scorer")

GROUP_ID = "fraudshield-scorer"
BATCH_SIZE = 100
# Touched on every loop: the container healthcheck reads its age
HEARTBEAT = Path(os.getenv("HEARTBEAT_FILE", "/tmp/scorer-heartbeat"))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    servers = kafka_bootstrap_servers()
    topic = os.getenv("KAFKA_TOPIC", "transactions")

    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())

    init_db()
    sessions = partial(Session, get_engine())
    model = FraudModel(model_dir())
    logger.info("history: %d stored transactions replayed", load_history(model, sessions))
    scorer = Scorer(model, sessions, Producer({"bootstrap.servers": servers}))

    consumer = Consumer(
        {
            "bootstrap.servers": servers,
            "group.id": GROUP_ID,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    )
    consumer.subscribe([topic])
    logger.info("consuming %s on %s", topic, servers)
    try:
        while not stop.is_set():
            HEARTBEAT.touch()
            messages = []
            for message in consumer.consume(BATCH_SIZE, timeout=1.0):
                if message.error() is None:
                    messages.append(message)
                elif message.error().fatal():
                    raise KafkaException(message.error())
                else:
                    logger.warning("kafka: %s", message.error())
            if not messages:
                continue
            # Any failure here stops the process before the commit: Docker restarts
            # it, the batch is read again and the history rebuilt from the database.
            result = scorer.process_batch(messages)
            consumer.commit(asynchronous=False)
            logger.info(
                "batch: %d messages, %d scored, %d alerts, %d duplicates, %d invalid, %.1f ms",
                result.messages,
                result.scored,
                result.alerts,
                result.duplicates,
                result.invalid,
                result.latency_ms,
            )
    finally:
        consumer.close()
        logger.info("stopped")


if __name__ == "__main__":
    main()
