"""What the scorer accepts from the transactions topic.

The limits match the database columns, so that a message accepted here can
always be stored.
"""

from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from app.schemas import TransactionIn


class Label(BaseModel):
    is_fraud: bool


class TransactionMessage(TransactionIn):
    id: str = Field(min_length=1, max_length=36)
    amount: float = Field(gt=0, lt=1e10, allow_inf_nan=False)
    currency: str = Field(min_length=3, max_length=3)
    merchant: str = Field(min_length=1, max_length=100)
    timestamp: datetime
    label: Label | None = None

    @field_validator("id", "client_id", "currency", "merchant", "country", "device")
    @classmethod
    def no_nul_byte(cls, value: str) -> str:
        # PostgreSQL cannot store it
        if "\x00" in value:
            raise ValueError("NUL character")
        return value
