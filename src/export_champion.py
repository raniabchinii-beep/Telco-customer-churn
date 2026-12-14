
"""Exporte le meilleur modèle sélectionné par evaluate.py vers deploy/."""

import json
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd


def main():
    # 1. Lire les résultats de l'évaluation
    with open("metrics/evaluation.json", "r") as f:
        results = json.load(f)

    champion = results["champion"]

    # 2. Associer chaque modèle à son fichier
    model_paths = {
        "logistic_regression": "models/logistic_regression.pkl",
        "random_forest": "models/random_forest.pkl",
    }

    model_path = model_paths[champion]

    # 3. Charger le modèle gagnant
    model = joblib.load(model_path)

    # 4. Créer le dossier de déploiement
    deploy_dir = Path("deploy")
    deploy_dir.mkdir(exist_ok=True)

    # 5. Exporter le modèle
    joblib.dump(model, deploy_dir / "model.pkl")

    # 6. Exporter le scaler du preprocessing
    shutil.copy(
        "data/processed/scaler.pkl",
        deploy_dir / "scaler.pkl"
    )

    # 7. Exporter les noms des variables utilisées
    test = pd.read_csv("data/processed/test.csv")
    feature_columns = [
        col for col in test.columns if col != "Churn"
    ]

    with open(deploy_dir / "feature_columns.json", "w") as f:
        json.dump(feature_columns, f, indent=4)

    # 8. Exporter les informations du modèle
    info = {
        "champion": champion,
        "selection_metric": results["selection_metric"],
        "metrics": results[champion],
        "model_file": model_path,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    }

    with open(deploy_dir / "model_info.json", "w") as f:
        json.dump(info, f, indent=4)

    print("\n========== MODEL EXPORT ==========")
    print(f"Champion : {champion}")
    print(f"F1-score : {results[champion]['f1']:.4f}")
    print("Fichiers exportés dans deploy/")


if __name__ == "__main__":
    main()
