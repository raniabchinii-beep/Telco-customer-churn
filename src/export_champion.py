"""Exporte le modèle 'champion' du Model Registry vers deploy/ (pour l'image Docker)."""
import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

REGISTERED_NAME = "telco-churn-logreg"
OUT = Path("deploy")


def main() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = MlflowClient()

    mv = client.get_model_version_by_alias(REGISTERED_NAME, "champion")
    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_NAME}@champion")
    run = client.get_run(mv.run_id)

    OUT.mkdir(exist_ok=True)
    joblib.dump(model, OUT / "model.pkl")

    # Le scaler du MÊME run que le modèle (évite un décalage avec un autre entraînement)
    with tempfile.TemporaryDirectory() as tmp:
        scaler = client.download_artifacts(mv.run_id, "preprocessing/scaler.pkl", dst_path=tmp)
        shutil.copy(scaler, OUT / "scaler.pkl")

    (OUT / "feature_columns.json").write_text(json.dumps(list(model.feature_names_in_)))
    info = {
        "registered_model": REGISTERED_NAME,
        "model_version": mv.version,
        "run_id": mv.run_id,
        "C": run.data.params.get("C"),
        "metrics": {k: round(v, 4) for k, v in run.data.metrics.items()},
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    }
    (OUT / "model_info.json").write_text(json.dumps(info, indent=2))
    print(f"Export OK : {REGISTERED_NAME} v{mv.version} -> deploy/")


if __name__ == "__main__":
    main()