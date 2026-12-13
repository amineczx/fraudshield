import logging

from confluent_kafka.admin import AdminClient
from sqlalchemy import text

from app.config import kafka_bootstrap_servers
from app.database import get_engine

logger = logging.getLogger(__name__)


def check_database() -> bool:
    try:
        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except Exception:
        logger.exception("database check failed")
        return False


def check_kafka() -> bool:
    try:
        admin = AdminClient({"bootstrap.servers": kafka_bootstrap_servers()})
        admin.list_topics(timeout=3)
        return True
    except Exception:
        logger.exception("kafka check failed")
        return False
