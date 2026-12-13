from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated

from fastapi import Depends, FastAPI, Query, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import health, models
from app.database import Base, get_engine, get_session
from app.schemas import Health, StatsSummary, TransactionPage


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(get_engine())
    yield


app = FastAPI(
    title="FraudShield API",
    description="Real-time bank fraud detection.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=Health, responses={503: {"model": Health}})
def get_health(response: Response) -> Health:
    database_ok = health.check_database()
    kafka_ok = health.check_kafka()
    if not (database_ok and kafka_ok):
        response.status_code = 503
    return Health(
        status="ok" if database_ok and kafka_ok else "error",
        database="ok" if database_ok else "error",
        kafka="ok" if kafka_ok else "error",
    )


@app.get("/transactions", response_model=TransactionPage)
def list_transactions(
    session: Annotated[Session, Depends(get_session)],
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    client_id: str | None = None,
    category: str | None = None,
    country: str | None = None,
    status: str | None = None,
    is_fraud_predicted: bool | None = None,
    min_amount: Annotated[float | None, Query(ge=0)] = None,
    max_amount: Annotated[float | None, Query(ge=0)] = None,
    start: datetime | None = None,
    end: datetime | None = None,
):
    tx = models.Transaction
    filters = []
    for column, value in (
        (tx.client_id, client_id),
        (tx.category, category),
        (tx.country, country),
        (tx.status, status),
        (tx.is_fraud_predicted, is_fraud_predicted),
    ):
        if value is not None:
            filters.append(column == value)
    if min_amount is not None:
        filters.append(tx.amount >= min_amount)
    if max_amount is not None:
        filters.append(tx.amount <= max_amount)
    if start is not None:
        filters.append(tx.timestamp >= start)
    if end is not None:
        filters.append(tx.timestamp <= end)

    total = session.scalar(select(func.count()).select_from(tx).where(*filters))
    items = session.scalars(
        select(tx)
        .where(*filters)
        .order_by(tx.timestamp.desc(), tx.id)
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return {"items": items, "total": total, "page": page, "page_size": page_size}


@app.get("/stats/summary", response_model=StatsSummary)
def stats_summary() -> StatsSummary:
    # Placeholder until transactions are scored and stored.
    return StatsSummary()
