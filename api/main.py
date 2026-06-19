"""
FastAPI serving endpoint for the fraud detection model.
"""
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np

app = FastAPI(title="Fraud Detection API", version="1.0.0")


class TransactionSequence(BaseModel):
    customer_id: str
    transactions: list[list[float]]  # (seq_len, n_features)


class PredictionResponse(BaseModel):
    customer_id: str
    fraud_probability: float
    alert: bool
    model_version: str


@app.post("/predict", response_model=PredictionResponse)
async def predict(payload: TransactionSequence):
    # TODO: load model and run inference
    fraud_prob = 0.0  # placeholder
    return PredictionResponse(
        customer_id=payload.customer_id,
        fraud_probability=fraud_prob,
        alert=fraud_prob > 0.5,
        model_version="v1.0.0"
    )


@app.get("/health")
async def health():
    return {"status": "ok"}
