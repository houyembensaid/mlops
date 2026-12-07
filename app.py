"""API REST FastAPI : expose la prédiction de churn (Atelier 4)."""
# pylint: disable=invalid-name,broad-exception-caught

from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

app = FastAPI(title="Customer Churn API", version="1.0")

model = None
scaler = None
load_error = None
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
except Exception as exc:
    load_error = str(exc)


class Customer(BaseModel):
    """Caractéristiques d'un client (colonnes de Churn_Modelling.csv)."""

    CreditScore: int = Field(..., ge=300, le=900)
    Geography: Literal["France", "Germany", "Spain"]
    Gender: Literal["Male", "Female"]
    Age: int = Field(..., ge=18, le=100)
    Tenure: int = Field(..., ge=0, le=10)
    Balance: float = Field(..., ge=0)
    NumOfProducts: int = Field(..., ge=1, le=4)
    HasCrCard: Literal[0, 1]
    IsActiveMember: Literal[0, 1]
    EstimatedSalary: float = Field(..., ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "CreditScore": 600,
                "Geography": "France",
                "Gender": "Male",
                "Age": 40,
                "Tenure": 3,
                "Balance": 60000,
                "NumOfProducts": 2,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 50000,
            }
        }
    }


@app.get("/")
def root():
    """Vérifie que l'API tourne et que le modèle est chargé."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(customer: Customer):
    """Prédit si le client va quitter la banque (1) ou non (0)."""
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503, detail=f"Modèle non chargé : {load_error}"
        )
    try:
        row = customer.model_dump()
        geography = row.pop("Geography")
        gender = row.pop("Gender")
        row["Geography_Germany"] = int(geography == "Germany")
        row["Geography_Spain"] = int(geography == "Spain")
        row["Gender_Male"] = int(gender == "Male")

        features = pd.DataFrame([row])[list(scaler.feature_names_in_)]
        x = scaler.transform(features)
        prediction = int(model.predict(x)[0])
        probability = float(model.predict_proba(x)[0][1])
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Erreur de prédiction : {exc}"
        ) from exc

    return {
        "prediction": prediction,
        "label": "Le client va partir" if prediction == 1 else "Le client reste",
        "churn_probability": round(probability, 4),
    }
