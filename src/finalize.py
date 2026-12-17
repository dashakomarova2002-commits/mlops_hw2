import json
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

bundle = joblib.load("models/airline_model.pkl")
model = bundle["model"]
features = bundle["features"]

test = pd.read_csv("data/processed/test.csv")
target_col = "satisfaction"

if target_col in test.columns:
    y_test = test[target_col].astype(int)
    X_test = test.reindex(columns=features, fill_value=0)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "f1_score": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
    }
    print("Finalize test metrics:")
    print(json.dumps(metrics, indent=2))

print("Finalize: airline_model.pkl проверен и готов.")