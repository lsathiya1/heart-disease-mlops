"""
Heart Disease Prediction API
FastAPI application serving the trained ML model.
"""

import os
import joblib
import logging
from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

# ---------- Logging ----------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------- App Initialization ----------
app = FastAPI(
    title="Heart Disease Prediction API",
    description="Predicts the likelihood of heart disease based on patient data.",
    version="1.0.0",
)

# Expose Prometheus metrics at /metrics
Instrumentator().instrument(app).expose(app)

# ---------- Load Model on Startup ----------
MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")
model = None

@app.on_event("startup")
def load_model():
    global model
    try:
        model = joblib.load(MODEL_PATH)
        logger.info(f"Model loaded successfully from {MODEL_PATH}")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

# ---------- Request Schema ----------
class PatientData(BaseModel):
    age: int = Field(..., ge=0, le=120, description="Age in years")
    sex: Literal[0, 1] = Field(..., description="0 = female, 1 = male")
    cp: Literal[0, 1, 2, 3] = Field(..., description="Chest pain type (0-3)")
    trestbps: int = Field(..., ge=50, le=250, description="Resting blood pressure")
    chol: int = Field(..., ge=100, le=600, description="Serum cholesterol mg/dl")
    fbs: Literal[0, 1] = Field(..., description="Fasting blood sugar > 120 (0/1)")
    restecg: Literal[0, 1, 2] = Field(..., description="Resting ECG results")
    thalach: int = Field(..., ge=50, le=250, description="Max heart rate achieved")
    exang: Literal[0, 1] = Field(..., description="Exercise induced angina (0/1)")
    oldpeak: float = Field(..., ge=0.0, le=10.0, description="ST depression")
    slope: Literal[0, 1, 2] = Field(..., description="Slope of peak exercise ST")
    ca: Literal[0, 1, 2, 3] = Field(..., description="Number of major vessels (0-3)")
    thal: Literal[0, 1, 2, 3] = Field(..., description="Thalassemia (0-3)")

    class Config:
        json_schema_extra = {
            "example": {
                "age": 54, "sex": 1, "cp": 0, "trestbps": 130, "chol": 250,
                "fbs": 0, "restecg": 1, "thalach": 150, "exang": 0,
                "oldpeak": 1.5, "slope": 2, "ca": 0, "thal": 2
            }
        }

# ---------- Response Schema ----------
class PredictionResponse(BaseModel):
    prediction: int
    prediction_label: str
    probability_no_disease: float
    probability_disease: float
    timestamp: str

# ---------- Endpoints ----------
@app.get("/")
def root():
    return {
        "message": "Heart Disease Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": datetime.utcnow().isoformat(),
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(data: PatientData):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Convert input to DataFrame (preserves column names for pipeline)
        input_df = pd.DataFrame([data.dict()])

        # Make prediction
        prediction = int(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]

        return PredictionResponse(
            prediction=prediction,
            prediction_label="Heart Disease" if prediction == 1 else "No Heart Disease",
            probability_no_disease=float(probabilities[0]),
            probability_disease=float(probabilities[1]),
            timestamp=datetime.utcnow().isoformat(),
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
