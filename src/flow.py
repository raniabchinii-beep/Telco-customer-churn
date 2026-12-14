
"""Prefect orchestration: MLflow -> prepare -> train both models -> validate -> registry."""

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
            f"{' '.join(args)} failed:\n{result.stderr[-1500:]}"
        )
    return result.stdout


@task(retries=3, retry_delay_seconds=10)
def check_mlflow() -> None:
    logger = get_run_logger()
    try:
        with urllib.request.urlopen(f"{MLFLOW_URI}/health", timeout=5) as r:
            logger.info(f"MLflow accessible (HTTP {r.status})")
    except Exception as e:
        raise ConnectionError(f"MLflow unavailable: {e}") from e


@task(retries=1, retry_delay_seconds=5, timeout_seconds=300)
def prepare_data() -> None:
    run_script(["src/prepare.py"])


@task(retries=2, retry_delay_seconds=15, timeout_seconds=900)
def train_model(c: float | None = None) -> None:
    cmd = ["src/train.py"]
    if c is not None:
        cmd += ["--C", str(c)]
    run_script(cmd)


@task(retries=2, retry_delay_seconds=15, timeout_seconds=900)
def train_random_forest() -> None:
    run_script(["src/train_random_forest.py"])


@task
def validate_model(min_auc: float, min_recall: float) -> dict:
    logger = get_run_logger()
    metrics = json.loads(
        (ROOT / "metrics" / "logistic_regression.json").read_text()
    )
    logger.info(
        f"Logistic Regression: AUC={metrics['roc_auc']:.3f}, "
        f"recall={metrics['recall']:.3f}"
    )
    if metrics["roc_auc"] < min_auc or metrics["recall"] < min_recall:
        raise ValueError("Logistic Regression did not meet quality thresholds.")
    return metrics


@task
def validate_random_forest(min_auc: float, min_recall: float) -> dict:
    logger = get_run_logger()
    metrics = json.loads(
        (ROOT / "metrics" / "random_forest.json").read_text()
    )
    logger.info(
        f"Random Forest: AUC={metrics['roc_auc']:.3f}, "
        f"recall={metrics['recall']:.3f}"
    )
    if metrics["roc_auc"] < min_auc or metrics["recall"] < min_recall:
        raise ValueError("Random Forest did not meet quality thresholds.")
    return metrics


@task(retries=2, retry_delay_seconds=10)
def register_model() -> None:
    run_script(["src/register_model.py"])


def log_failure(flow, flow_run, state) -> None:
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    with open(log_dir / "pipeline_failures.log", "a", encoding="utf-8") as f:
        f.write(
            f"{datetime.now().isoformat(timespec='seconds')} "
            f"| run={flow_run.name} | state={state.name} "
            f"| {state.message}\n"
        )


@flow(name="telco-churn-pipeline", log_prints=True, on_failure=[log_failure])
def churn_pipeline(
    min_auc: float = 0.80,
    min_recall: float = 0.70,
    c: float | None = None,
):
    check_mlflow()
    prepare_data()

    train_model(c)
    train_random_forest()

    lr_metrics = validate_model(min_auc, min_recall)
    rf_metrics = validate_random_forest(min_auc, min_recall)

    # Keep the existing registration script for Logistic Regression.
    register_model()

    print("Pipeline completed.")
    print(f"Logistic Regression AUC: {lr_metrics['roc_auc']:.3f}")
    print(f"Random Forest AUC: {rf_metrics['roc_auc']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-auc", type=float, default=0.80)
    parser.add_argument("--min-recall", type=float, default=0.70)
    parser.add_argument("--C", type=float, default=None)
    args = parser.parse_args()

    churn_pipeline(
        min_auc=args.min_auc,
        min_recall=args.min_recall,
        c=args.C,
    )
