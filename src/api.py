"""API de prédiction du churn (FastAPI)."""
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from prepare import clean_column_name  # même nettoyage qu'à l'entraînement

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]

model = joblib.load(DEPLOY / "model.pkl")
scaler = joblib.load(DEPLOY / "scaler.pkl")
FEATURES = json.loads((DEPLOY / "feature_columns.json").read_text())
INFO = json.loads((DEPLOY / "model_info.json").read_text())

app = FastAPI(title="Telco Churn API", version=str(INFO.get("model_version", "dev")))


class Customer(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


def to_features(customer: Customer) -> pd.DataFrame:
    """Reproduit le preprocessing d'entraînement pour UN client."""
    df = pd.DataFrame([customer.model_dump()])
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    df = pd.get_dummies(df, columns=cat_cols, dtype=int)
    df.columns = [clean_column_name(c) for c in df.columns]
    # Même colonnes, même ordre que le train (les colonnes absentes valent 0,
    # la catégorie de référence supprimée par drop_first est ignorée)
    df = df.reindex(columns=FEATURES, fill_value=0)
    df[NUMERIC] = scaler.transform(df[NUMERIC])
    return df


@app.get("/health")
def health():
    return {"status": "ok", "model_version": INFO.get("model_version")}


@app.get("/model-info")
def model_info():
    return INFO


@app.post("/predict")
def predict(customer: Customer):
    proba = float(model.predict_proba(to_features(customer))[0, 1])
    return {
        "churn_probability": round(proba, 4),
        "churn_prediction": int(proba >= 0.5),
        "model_version": INFO.get("model_version"),
    }