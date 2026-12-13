"""Enregistre le meilleur run dans le Model Registry MLflow et définit l'alias 'champion'."""
import argparse
import os

import mlflow
from mlflow.tracking import MlflowClient

EXPERIMENT = "telco-churn"
REGISTERED_NAME = "telco-churn-logreg"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", default="roc_auc",
                        help="Métrique de sélection : roc_auc, recall, f1...")
    args = parser.parse_args()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = MlflowClient()

    # 1. Meilleur run de la régression logistique selon la métrique choisie
    exp = client.get_experiment_by_name(EXPERIMENT)
    runs = client.search_runs(
        [exp.experiment_id],
        filter_string="params.model_type = 'logistic_regression'",
        order_by=[f"metrics.{args.metric} DESC"],
        max_results=1,
    )
    if not runs:
        raise SystemExit("Aucun run trouvé : lance d'abord python src/train.py")
    best = runs[0]
    score = best.data.metrics[args.metric]
    print(f"Meilleur run : {best.info.run_name} | {args.metric} = {score:.4f}")

    # 2. Enregistrement : crée une nouvelle version du modèle
    model_uri = best.data.tags.get("model_uri", f"runs:/{best.info.run_id}/model")
    mv = mlflow.register_model(model_uri, REGISTERED_NAME)
    print(f"Version enregistrée : {REGISTERED_NAME} v{mv.version}")

    # 3. Métadonnées de traçabilité
    client.set_model_version_tag(REGISTERED_NAME, mv.version, args.metric, f"{score:.4f}")
    client.set_model_version_tag(REGISTERED_NAME, mv.version, "run_id", best.info.run_id)
    client.update_model_version(
        REGISTERED_NAME, mv.version,
        description=f"Régression logistique, C={best.data.params['C']}, {args.metric}={score:.4f}",
    )

    # 4. Alias : 'champion' pointe vers la version à utiliser
    client.set_registered_model_alias(REGISTERED_NAME, "champion", mv.version)
    print(f"Alias 'champion' -> v{mv.version}")

    # 5. Vérification : chargement via l'alias, comme le fera un déploiement
    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_NAME}@champion")
    print("Chargement OK :", type(model).__name__)


if __name__ == "__main__":
    main()