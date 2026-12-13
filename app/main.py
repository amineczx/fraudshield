import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import health, models
from app.database import Base, get_engine, get_session
from app.schemas import (
    Health,
    ModelInfo,
    Prediction,
    StatsSummary,
    TransactionIn,
    TransactionPage,
)
from ml.config import model_dir
from ml.model import FraudModel
from ml.train import is_trained

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(get_engine())
    directory = model_dir()
    app.state.model = FraudModel(directory) if is_trained(directory) else None
    if app.state.model is None:
        logger.warning("no model in %s: run python -m ml.train", directory)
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


def get_model(request: Request) -> FraudModel:
    if request.app.state.model is None:
        raise HTTPException(status_code=503, detail="model not trained")
    return request.app.state.model


@app.post("/predict", response_model=Prediction)
def predict(tx: TransactionIn, model: Annotated[FraudModel, Depends(get_model)]):
    data = tx.model_dump()
    data["timestamp"] = data["timestamp"] or datetime.now(timezone.utc)
    return {"transaction_id": data["id"] or str(uuid.uuid4()), **model.predict(data)}


@app.get("/model/info", response_model=ModelInfo)
def model_info(model: Annotated[FraudModel, Depends(get_model)]):
    return {**model.metadata, "metrics": model.metrics}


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
