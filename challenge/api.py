from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import datetime, timezone
import pandas as pd

from predictor import predict_range
from data_fetcher import fetch_btc_data

app = FastAPI(title="BTC Range Predictor API")

class PredictionResponse(BaseModel):
    current_price: float
    lower_bound: float
    upper_bound: float
    timestamp: str

class HealthResponse(BaseModel):
    status: str

@app.get("/health", response_model=HealthResponse)
def health_check():
    return {"status": "ok"}

@app.get("/predict", response_model=PredictionResponse)
def get_prediction():
    try:
        df = fetch_btc_data()
        closes = df["close"].values
        volumes = df["volume"].values
        
        # We reuse predict_range from predictor.py
        pred = predict_range(closes, volumes=volumes, use_funding=True)
        
        now = datetime.now(timezone.utc).isoformat()
        
        return {
            "current_price": pred["current"],
            "lower_bound": pred["lower"],
            "upper_bound": pred["upper"],
            "timestamp": now
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
