"""Локальный REST API. При старте загружается один проверенный артефакт."""

from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from src.models.predict import load_model, predict_one
from src.schema import MODEL_PATH

Status = Annotated[int, Field(ge=-2, le=9)]
Payment = Annotated[int, Field(ge=0)]


class ClientData(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    LIMIT_BAL: int = Field(gt=0)
    SEX: int = Field(ge=1, le=2)
    EDUCATION: int = Field(ge=0, le=6)
    MARRIAGE: int = Field(ge=0, le=3)
    AGE: int = Field(ge=18, le=100)
    PAY_0: Status
    PAY_2: Status
    PAY_3: Status
    PAY_4: Status
    PAY_5: Status
    PAY_6: Status
    BILL_AMT1: int
    BILL_AMT2: int
    BILL_AMT3: int
    BILL_AMT4: int
    BILL_AMT5: int
    BILL_AMT6: int
    PAY_AMT1: Payment
    PAY_AMT2: Payment
    PAY_AMT3: Payment
    PAY_AMT4: Payment
    PAY_AMT5: Payment
    PAY_AMT6: Payment


class Prediction(BaseModel):
    default_prediction: Literal[0, 1]
    default_probability: float = Field(ge=0, le=1)


def create_app(model_path=MODEL_PATH):
    @asynccontextmanager
    async def lifespan(app):
        app.state.model = load_model(model_path)
        yield

    app = FastAPI(title="Credit scoring • UCI", version="1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict", response_model=Prediction)
    def predict(data: ClientData, request: Request):
        return predict_one(request.app.state.model, data.model_dump())

    return app


app = create_app()
