"""Orchestration Prefect : check MLflow -> prepare -> train -> validation -> registry."""
import argparse
import json
import os
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

from prefect import flow, get_run_logger, task

ROOT = Path(__file__).resolve().parents[1]
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")


def run_script(args: list[str]) -> str:
    """Lance un script Python du projet ; lève une erreur s'il échoue."""
    logger = get_run_logger()
    result = subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    if result.stdout:
        logger.info(result.stdout.strip())
    if result.returncode != 0:
        raise RuntimeError(
            f"{' '.join(args)} a échoué (code {result.returncode}) :\n{result.stderr[-1500:]}"
        )
    return result.stdout


# ---------- Tasks ----------

@task(retries=3, retry_delay_seconds=10)
def check_mlflow() -> None:
    """Panne temporaire possible (serveur pas démarré) -> 3 nouvelles tentatives."""
    logger = get_run_logger()
    try:
        with urllib.request.urlopen(f"{MLFLOW_URI}/health", timeout=5) as r:
            logger.info(f"MLflow accessible (HTTP {r.status})")
    except Exception as e:
        raise ConnectionError(f"MLflow injoignable sur {MLFLOW_URI} : {e}") from e


@task(retries=1, retry_delay_seconds=5, timeout_seconds=300)
def prepare_data() -> None:
    run_script(["src/prepare.py"])


@task(retries=2, retry_delay_seconds=15, timeout_seconds=900)
def train_model(c: float | None = None) -> None:
    cmd = ["src/train.py"]
    if c is not None:
        cmd += ["--C", str(c)]
    run_script(cmd)


@task  # pas de retry : une métrique trop basse ne se corrige pas en réessayant
def validate_model(min_auc: float, min_recall: float) -> dict:
    """Garde-fou qualité : on n'enregistre pas un modèle trop faible."""
    logger = get_run_logger()
    metrics = json.loads((ROOT / "metrics" / "logistic_regression.json").read_text())
    logger.info(f"Métriques : AUC={metrics['roc_auc']:.3f} | recall={metrics['recall']:.3f}")
    if metrics["roc_auc"] < min_auc or metrics["recall"] < min_recall:
        raise ValueError(
            f"Modèle refusé : AUC={metrics['roc_auc']:.3f} (min {min_auc}), "
            f"recall={metrics['recall']:.3f} (min {min_recall})"
        )
    return metrics


@task(retries=2, retry_delay_seconds=10)
def register_model() -> None:
    run_script(["src/register_model.py"])


# ---------- Hook d'échec ----------

def log_failure(flow, flow_run, state) -> None:
    """Appelé automatiquement quand le flow échoue : trace dans un fichier."""
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    with open(log_dir / "pipeline_failures.log", "a", encoding="utf-8") as f:
        f.write(
            f"{datetime.now().isoformat(timespec='seconds')} | run={flow_run.name} "
            f"| état={state.name} | {state.message}\n"
        )


# ---------- Flow ----------

@flow(name="telco-churn-pipeline", log_prints=True, on_failure=[log_failure])
def churn_pipeline(min_auc: float = 0.80, min_recall: float = 0.70, c: float | None = None):
    check_mlflow()
    prepare_data()
    train_model(c)
    metrics = validate_model(min_auc, min_recall)
    register_model()
    print(f"Pipeline terminé : AUC={metrics['roc_auc']:.3f}, recall={metrics['recall']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-auc", type=float, default=0.80)
    parser.add_argument("--min-recall", type=float, default=0.70)
    parser.add_argument("--C", type=float, default=None)
    a = parser.parse_args()
    churn_pipeline(min_auc=a.min_auc, min_recall=a.min_recall, c=a.C)