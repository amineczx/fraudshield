from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session

from app.config import database_url


class Base(DeclarativeBase):
    pass


@lru_cache
def get_engine() -> Engine:
    return create_engine(database_url(), pool_pre_ping=True)


def init_db(engine: Engine | None = None) -> None:
    """Create the tables, and add the columns that an older database is missing.

    Only handles new nullable columns and their indexes, which is all we need.
    """
    engine = engine or get_engine()
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        inspector = inspect(connection)
        for table in Base.metadata.sorted_tables:
            existing = {column["name"] for column in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name not in existing:
                    kind = column.type.compile(engine.dialect)
                    connection.execute(
                        text(f"ALTER TABLE {table.name} ADD COLUMN {column.name} {kind}")
                    )
            for index in table.indexes:
                index.create(connection, checkfirst=True)


def get_session() -> Iterator[Session]:
    with Session(get_engine()) as session:
        yield session
