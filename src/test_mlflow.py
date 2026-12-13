import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("telco-churn")

with mlflow.start_run(run_name="test"):
    mlflow.log_param("model", "test")
    mlflow.log_metric("accuracy", 0.5)

print("Run enregistré, regarde l'interface MLflow")