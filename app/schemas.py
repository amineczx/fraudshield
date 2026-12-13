from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ml.features import CATEGORIES


class TransactionIn(BaseModel):
    """A transaction to score, as published by the generator."""

    id: str | None = None
    client_id: str = Field(min_length=1, max_length=20)
    amount: float = Field(gt=0, allow_inf_nan=False)
    category: Literal[tuple(CATEGORIES)]
    country: str = Field(min_length=2, max_length=2)
    device: str = Field(min_length=1, max_length=50)
    timestamp: datetime | None = None
    currency: str | None = None
    merchant: str | None = None


class Reason(BaseModel):
    feature: str
    value: float
    contribution: float
    description: str


class Prediction(BaseModel):
    transaction_id: str
    score: float
    is_fraud: bool
    decision: Literal["fraud", "legitimate"]
    threshold: float
    reasons: list[Reason]


class ModelInfo(BaseModel):
    version: str
    trained_at: datetime
    threshold: float
    features: list[str]
    dataset: dict
    metrics: dict


class TransactionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    client_id: str
    amount: float
    currency: str
    merchant: str
    category: str
    country: str
    device: str
    timestamp: datetime
    score: float | None
    is_fraud_predicted: bool | None
    status: str


class TransactionPage(BaseModel):
    items: list[TransactionOut]
    total: int
    page: int
    page_size: int


AlertStatus = Literal["OPEN", "CONFIRMED", "FALSE_POSITIVE"]


class AlertOut(BaseModel):
    id: int
    transaction_id: str
    status: AlertStatus
    score: float
    reason: str
    reasons: list[Reason]
    created_at: datetime
    client_id: str
    amount: float
    currency: str
    merchant: str
    category: str
    country: str


class AlertPage(BaseModel):
    items: list[AlertOut]
    total: int
    page: int
    page_size: int


class AlertUpdate(BaseModel):
    status: AlertStatus


class StatsSummary(BaseModel):
    total_transactions: int = 0
    total_fraud_predicted: int = 0
    total_alerts: int = 0
    fraud_rate: float = 0.0
    # Amount of the flagged transactions, false positives excluded
    blocked_amount: float = 0.0
    avg_latency_ms: float | None = None
    # Against the generator's labels; None while undefined
    precision: float | None = None
    recall: float | None = None
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0


class MinuteStats(BaseModel):
    minute: datetime
    transactions: int
    frauds: int


class CountryStats(BaseModel):
    country: str
    transactions: int
    frauds: int


class Health(BaseModel):
    status: str
    database: str
    kafka: str
