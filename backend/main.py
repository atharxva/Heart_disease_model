import os
from typing import Optional, Union
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd

# Initialize the FastAPI application instance
app = FastAPI()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Locate and load the serialized heart disease pipeline model once on startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../heart_pipeline.pkl")
model = joblib.load(MODEL_PATH)


class PatientData(BaseModel):
    """
    Pydantic schema representing input patient attributes for validation.
    Defaults to None for fields where missing values are supported, 
    as the pipeline contains imputation logic.
    """
    age: float
    sex: str
    dataset: str
    cp: str
    trestbps: Optional[float] = None
    chol: Optional[float] = None
    fbs: Optional[Union[bool, str]] = None
    restecg: Optional[str] = None
    thalch: Optional[float] = None
    exang: Optional[Union[bool, str]] = None
    oldpeak: Optional[float] = None
    slope: Optional[str] = None


@app.get("/")
def home():
    """
    Base home endpoint. Returns a health status message to indicate the API is up.
    """
    return {"message": "Heart Disease API Running"}


@app.post("/predict")
def predict(data: PatientData):
    """
    POST endpoint to predict the probability and occurrence of heart disease.
    
    1. Validates input JSON using the Pydantic schema.
    2. Converts validated data dictionary into a Pandas DataFrame.
    3. Feeds the DataFrame to the pipeline (Imputation -> Encoding -> Scaling -> Classifier).
    4. Extracts prediction class and target class probability.
    5. Returns prediction outputs in a structured JSON response.
    """
    # 1. Convert validated Pydantic model into a dictionary
    data_dict = data.model_dump()
    
    # 2. Convert dictionary into a 1-row Pandas DataFrame
    # Note: Scikit-learn pipelines trained with pandas DataFrames expect the same column headers.
    df = pd.DataFrame([data_dict])
    
    # 3. Perform prediction and extract probabilities using the pipeline
    prediction = int(model.predict(df)[0])
    probabilities = model.predict_proba(df)[0]
    
    # probability of heart disease (class 1)
    heart_disease_probability = float(probabilities[1])
    
    # 4. Return structured JSON payload
    return {
        "prediction": prediction,
        "probability": heart_disease_probability,
        "status": "success"
    }
