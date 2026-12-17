import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow_new.db")
mlflow.set_experiment("airline-satisfaction")

bundle = joblib.load("models/airline_model.pkl")
model = bundle["model"]

# Разрешаем skops доверять типу TreePredictor
TRUSTED_TYPES = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]

with mlflow.start_run(run_name="register-champion"):
    mlflow.log_params({
        "model_type": "HistGradientBoostingClassifier",
        "learning_rate": 0.0813,
        "max_iter": 689,
        "max_leaf_nodes": 53,
    })
    mlflow.log_metrics({
        "f1_score": 0.9590,
        "roc_auc": 0.9953,
    })
    mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        registered_model_name="airline_hgb",
        skops_trusted_types=TRUSTED_TYPES,
    )
    mlflow.log_artifact("models/airline_model.pkl")

client = MlflowClient(tracking_uri="sqlite:///mlflow_new.db")
versions = client.search_model_versions("name='airline_hgb'")
version = sorted([int(v.version) for v in versions])[-1]
client.set_registered_model_alias("airline_hgb", "champion", str(version))
print("Registered airline_hgb version", version, "with alias champion")