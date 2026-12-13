"""Publish synthetic transactions to Kafka at a configurable rate."""

import json
import logging
import os
import signal
import threading
import time

from confluent_kafka import Producer

from generator.transactions import TransactionGenerator

logger = logging.getLogger("generator")


def on_delivery(error, message) -> None:
    if error is not None:
        logger.error("delivery failed: %s", error)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:9094")
    topic = os.getenv("KAFKA_TOPIC", "transactions")
    rate = float(os.getenv("TRANSACTIONS_PER_SECOND", "5"))
    if rate <= 0:
        raise SystemExit("TRANSACTIONS_PER_SECOND must be greater than 0")

    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())

    producer = Producer({"bootstrap.servers": servers})
    generator = TransactionGenerator()
    logger.info("publishing to %s on %s at %s tx/s", topic, servers, rate)

    sent = 0
    next_send = time.monotonic()
    while not stop.is_set():
        transaction = generator.next()
        producer.produce(
            topic,
            key=transaction["client_id"],
            value=json.dumps(transaction),
            on_delivery=on_delivery,
        )
        producer.poll(0)
        sent += 1
        if sent % 100 == 0:
            logger.info("%d transactions sent", sent)
        next_send += 1 / rate
        stop.wait(max(0.0, next_send - time.monotonic()))

    producer.flush(10)
    logger.info("stopped after %d transactions", sent)


if __name__ == "__main__":
    main()
