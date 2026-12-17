import json, os, joblib, pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

os.makedirs("metrics", exist_ok=True)
bundle = joblib.load("models/airline_model.pkl")
model = bundle["model"]
feats = bundle["features"]

test = pd.read_csv("data/processed/test.csv")
target_candidates = ["satisfaction", "target", "label", "y"]
target_col = next((c for c in target_candidates if c in test.columns), test.columns[-1])
y = test[target_col]
if y.dtype == object:
    y = y.map({"neutral or dissatisfied": 0, "satisfied": 1})

X = test.reindex(columns=feats, fill_value=0)
pred = model.predict(X)
proba = model.predict_proba(X)[:, 1]

metrics = {
    "accuracy": float(accuracy_score(y, pred)),
    "precision": float(precision_score(y, pred)),
    "recall": float(recall_score(y, pred)),
    "f1_score": float(f1_score(y, pred)),
    "roc_auc": float(roc_auc_score(y, proba)),
}
with open("metrics/eval.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))