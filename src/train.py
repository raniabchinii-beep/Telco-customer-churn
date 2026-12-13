"""Entraînement de la régression logistique avec suivi MLflow."""
import argparse
import json
import os
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # pas d'affichage : on enregistre seulement les images
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

TARGET = "Churn"
MODEL_NAME = "logistic_regression"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--C", type=float, default=None,
                        help="Remplace C de params.yaml (pour les expérimentations)")
    args = parser.parse_args()

    with open("params.yaml") as f:
        params = yaml.safe_load(f)["train"][MODEL_NAME]
    params_source = "params.yaml"
    if args.C is not None:
        params["C"] = args.C
        params_source = "cli"

    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

    model = LogisticRegression(**params, class_weight="balanced")

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("telco-churn")

    with mlflow.start_run(run_name=f"{MODEL_NAME}_C{params['C']}"):
        # 1. Paramètres
        mlflow.log_param("model_type", MODEL_NAME)
        mlflow.log_param("class_weight", "balanced")
        mlflow.log_params(params)
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.set_tag("params_source", params_source)

        # 2. Entraînement
        model.fit(X_train, y_train)

        # 3. Évaluation sur le test
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
        }
        mlflow.log_metrics(metrics)

        # 4. Matrice de confusion
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax)
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        # 5. Courbe ROC
        fig, ax = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax)
        mlflow.log_figure(fig, "roc_curve.png")
        plt.close(fig)

        # 6. Coefficients
        coefs = pd.Series(model.coef_[0], index=X_train.columns)
        coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).index)
        mlflow.log_dict(coefs.round(4).to_dict(), "coefficients.json")

        # 7. Scaler + modèle ; on garde l'URI du modèle dans un tag
        mlflow.log_artifact("data/processed/scaler.pkl", artifact_path="preprocessing")
        info = mlflow.sklearn.log_model(model, artifact_path="model")
        mlflow.set_tag("model_uri", info.model_uri)

    # 8. Sorties locales suivies par DVC
    Path("models").mkdir(exist_ok=True)
    Path("metrics").mkdir(exist_ok=True)
    joblib.dump(model, f"models/{MODEL_NAME}.pkl")
    with open(f"metrics/{MODEL_NAME}.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"C = {params['C']} |", {k: round(v, 3) for k, v in metrics.items()})


if __name__ == "__main__":
    main()