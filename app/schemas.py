from datetime import datetime

from pydantic import BaseModel, ConfigDict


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


class StatsSummary(BaseModel):
    total_transactions: int = 0
    total_fraud_predicted: int = 0
    total_alerts: int = 0
    fraud_rate: float = 0.0


class Health(BaseModel):
    status: str
    database: str
    kafka: str
