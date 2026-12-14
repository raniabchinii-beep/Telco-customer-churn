
"""Évaluation et comparaison des modèles Telco Customer Churn."""

import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

TARGET = "Churn"


def evaluate_model(model, X_test, y_test):
    """Calcule les métriques d'un modèle."""

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }


def main():

    # 1. Charger les données de test
    test = pd.read_csv("data/processed/test.csv")

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]

    # 2. Charger les modèles entraînés
    logistic_model = joblib.load("models/logistic_regression.pkl")
    rf_model = joblib.load("models/random_forest.pkl")

    # 3. Évaluer Logistic Regression
    logistic_metrics = evaluate_model(
        logistic_model, X_test, y_test
    )

    # 4. Évaluer Random Forest
    rf_metrics = evaluate_model(
        rf_model, X_test, y_test
    )

    # 5. Sélectionner le champion selon F1-score
    champion = (
        "logistic_regression"
        if logistic_metrics["f1"] >= rf_metrics["f1"]
        else "random_forest"
    )

    # 6. Organiser les résultats
    results = {
        "logistic_regression": logistic_metrics,
        "random_forest": rf_metrics,
        "champion": champion,
        "selection_metric": "f1",
    }

    # 7. Sauvegarder les métriques
    Path("metrics").mkdir(exist_ok=True)

    with open("metrics/evaluation.json", "w") as f:
        json.dump(results, f, indent=4)

    # 8. Afficher les résultats
    print("\n========== MODEL EVALUATION ==========")

    for name, metrics in results.items():
        if isinstance(metrics, dict):
            print(f"\n{name.upper()}")
            for metric, value in metrics.items():
                print(f"{metric}: {value:.4f}")

    print(f"\nCHAMPION: {champion}")


if __name__ == "__main__":
    main()
