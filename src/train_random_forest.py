import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


def main():
    # Load parameters
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)["train"]["random_forest"]

    # Load processed data
    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")

    X_train = train.drop(columns=["Churn"])
    y_train = train["Churn"]

    X_test = test.drop(columns=["Churn"])
    y_test = test["Churn"]

    # Create and train model
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    # Evaluation
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }

    # MLflow
    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    )
    mlflow.set_experiment("telco-churn")

    with mlflow.start_run(run_name="random_forest"):
        mlflow.log_param("model_type", "random_forest")
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        mlflow.log_dict(
            {"confusion_matrix": confusion_matrix(y_test, predictions).tolist()},
            "confusion_matrix.json",
        )

        mlflow.sklearn.log_model(
            model,
            name="random_forest",
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )
        
    # Save model and metrics
    Path("models").mkdir(exist_ok=True)
    Path("metrics").mkdir(exist_ok=True)

    joblib.dump(model, "models/random_forest.pkl")

    with open("metrics/random_forest.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("Random Forest results:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()