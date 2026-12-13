from datetime import datetime, timezone
from decimal import Decimal

from sqlalchemy import JSON, DateTime, ForeignKey, Numeric, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Transaction(Base):
    __tablename__ = "transactions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    client_id: Mapped[str] = mapped_column(String(20), index=True)
    amount: Mapped[Decimal] = mapped_column(Numeric(12, 2))
    currency: Mapped[str] = mapped_column(String(3))
    merchant: Mapped[str] = mapped_column(String(100))
    category: Mapped[str] = mapped_column(String(30), index=True)
    country: Mapped[str] = mapped_column(String(2))
    device: Mapped[str] = mapped_column(String(50))
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    score: Mapped[float | None]
    is_fraud_predicted: Mapped[bool | None]
    status: Mapped[str] = mapped_column(String(20), default="pending", index=True)
    # Filled by the scorer
    reasons: Mapped[list | None] = mapped_column(JSON)
    latency_ms: Mapped[float | None]
    scored_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    # Ground truth sent by the generator: only used to measure the model
    is_fraud_actual: Mapped[bool | None]

    alerts: Mapped[list["Alert"]] = relationship(back_populates="transaction")


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(primary_key=True)
    transaction_id: Mapped[str] = mapped_column(ForeignKey("transactions.id"), index=True)
    score: Mapped[float]
    reason: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(20), default="OPEN", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    transaction: Mapped[Transaction] = relationship(back_populates="alerts")
