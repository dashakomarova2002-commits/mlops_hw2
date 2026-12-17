import json
import os
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from scipy.stats import ttest_rel
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from src.features import (
    BINARY_MAPS,
    add_zero_indicators,
    add_aggregates,
    fill_zero_ratings,
    encode_binary,
    drop_service_columns,
)

TRUSTED_TYPES = [
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
]

os.makedirs("models", exist_ok=True)
os.makedirs("metrics", exist_ok=True)

# --- данные ---
train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")

target_col = "satisfaction"
X_train = train.drop(columns=[target_col])
y_train = train[target_col].astype(int)
X_test = test.drop(columns=[target_col])
y_test = test[target_col].astype(int)

features = list(X_train.columns)

preprocessor = joblib.load("models/preprocessor.pkl")

# --- CV и сравнение моделей ---
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

hgb_params = {
    "l2_regularization": 0.15382308040278994,
    "learning_rate": 0.08138233922650512,
    "max_bins": 128,
    "max_iter": 689,
    "max_leaf_nodes": 53,
    "min_samples_leaf": 37,
    "random_state": 42,
}

models = {
    "kNN": KNeighborsClassifier(n_neighbors=15),
    "RF": RandomForestClassifier(
        n_estimators=300, max_depth=None, random_state=42, n_jobs=-1
    ),
    "HGB": HistGradientBoostingClassifier(**hgb_params),
}

cv_scores = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
    cv_scores[name] = scores
    print(f"{name} CV F1: {scores.mean():.4f}")

print("\n=== Сводка по CV F1 ===")
summary = pd.DataFrame(
    {
        "model": list(cv_scores.keys()),
        "cv_f1": [s.mean() for s in cv_scores.values()],
        "cv_f1_std": [s.std() for s in cv_scores.values()],
    }
)
print(summary)

t_stat, p_val = ttest_rel(cv_scores["RF"], cv_scores["HGB"])
print(f"\nПарный t-тест RF vs HGB: t={t_stat:.3f}, p={p_val:.4f}")
if p_val >= 0.05:
    print("Различие незначимо, выбираем по скорости/интерпретируемости")

final_name = "HistGradientBoosting"
final_model = HistGradientBoostingClassifier(**hgb_params)
final_model.fit(X_train, y_train)

print(f"\nФинальная модель: {final_name}")

# --- оценка на тесте ---
y_pred = final_model.predict(X_test)
y_proba = final_model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred)),
    "f1_score": float(f1_score(y_test, y_pred)),
    "roc_auc": float(roc_auc_score(y_test, y_proba)),
}
print("\nTest metrics:")
print(json.dumps(metrics, indent=2))

# --- сохраняем единый бандл ---
bundle = {
    "model": final_model,
    "model_name": final_name,
    "preprocessor": preprocessor,
    "features": features,
    "experiment": {
        "cv_f1": {k: float(v.mean()) for k, v in cv_scores.items()},
        "hgb_params": hgb_params,
        "test_metrics": metrics,
    },
}
joblib.dump(bundle, "models/airline_model.pkl")
print("Сохранён models/airline_model.pkl")

# --- MLflow ---
mlflow.set_tracking_uri("sqlite:///mlflow_new.db")
mlflow.set_experiment("airline-satisfaction")

with mlflow.start_run(run_name="HistGradientBoosting-final"):
    mlflow.log_params(
        {
            "model_type": final_name,
            "learning_rate": hgb_params["learning_rate"],
            "max_iter": hgb_params["max_iter"],
            "max_leaf_nodes": hgb_params["max_leaf_nodes"],
            "min_samples_leaf": hgb_params["min_samples_leaf"],
            "l2_regularization": hgb_params["l2_regularization"],
        }
    )
    mlflow.log_metrics(metrics)
    mlflow.log_artifact("models/airline_model.pkl")

    try:
        mlflow.sklearn.log_model(
            sk_model=final_model,
            name="model",
            registered_model_name=f"airline_{final_name.lower()}",
            skops_trusted_types=TRUSTED_TYPES,
        )
    except TypeError:
        # fallback для старых версий MLflow
        mlflow.sklearn.log_model(
            sk_model=final_model,
            artifact_path="model",
            registered_model_name=f"airline_{final_name.lower()}",
            skops_trusted_types=TRUSTED_TYPES,
        )

    try:
        with open("experiment.json", "w", encoding="utf-8") as f:
            json.dump(bundle["experiment"], f, indent=2, ensure_ascii=False)
        mlflow.log_artifact("experiment.json")
    except Exception as e:
        print(f"Не удалось сохранить experiment.json: {e}")

print("MLflow run completed.")