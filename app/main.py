from datetime import date
from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.predictor import RainfallPredictor


app = FastAPI(
    title="San Diego Rainfall Prediction API",
    description="Rainfall predictions from calibrated machine-learning models.",
    version="0.1.0",
)

STATIC_DIRECTORY = (
    Path(__file__).resolve().parent / "static"
)

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIRECTORY),
    name="static",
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

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(
        STATIC_DIRECTORY / "index.html"
    )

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