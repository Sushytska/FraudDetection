from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid")  # unnown fields will raise an error 422

    step: int = Field(ge=1, description="Hour of the transaction, starting from 1")
    type: Literal["TRANSFER", "CASH_OUT"]
    amount: float = Field(ge=0)
    oldbalanceOrg: float = Field(ge=0)
    oldbalanceDest: float = Field(ge=0)


class Prediction(BaseModel):
    probability: float
    is_fraud: bool
