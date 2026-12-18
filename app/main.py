from datetime import date

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.predictor import RainfallPredictor


app = FastAPI(
    title="San Diego Rainfall Prediction API",
    description="Rainfall predictions from calibrated machine-learning models.",
    version="0.1.0",
)


predictor = RainfallPredictor()


class PredictionRequest(BaseModel):
    latitude: float = Field(
        ...,
        ge=-90,
        le=90,
    )
    longitude: float = Field(
        ...,
        ge=-180,
        le=180,
    )
    date: date


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "message": "Rainfall prediction API is running.",
    }


@app.post("/predict")
def predict_rainfall(request: PredictionRequest):
    try:
        return predictor.predict(
            latitude=request.latitude,
            longitude=request.longitude,
            target_date=request.date,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )