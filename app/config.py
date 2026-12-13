import os


def database_url() -> str:
    return os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://fraudshield:fraudshield@127.0.0.1:5434/fraudshield",
    )


def kafka_bootstrap_servers() -> str:
    return os.getenv("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:9094")
