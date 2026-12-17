import json
import os

import numpy as np
import pandas as pd


def psi(expected, actual, bins=10):
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    bp = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(bp) < 2:
        return 0.0
    e = np.histogram(expected, bins=bp)[0] / max(len(expected), 1)
    a = np.histogram(actual, bins=bp)[0] / max(len(actual), 1)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def main():
    ref = pd.read_csv("data/processed/train.csv")
    cur = pd.read_csv("data/processed/test.csv")

    target_col = "satisfaction"

    # Берём только числовые входные признаки, исключая целевую переменную
    feature_cols = [
        c
        for c in ref.select_dtypes(include=[np.number]).columns
        if c in cur.columns and c != target_col
    ]

    psi_vals = {
        c: psi(ref[c].dropna().values, cur[c].dropna().values)
        for c in feature_cols
    }
    drifted = [k for k, v in psi_vals.items() if v > 0.2]

    summary = {
        "n_numeric_features": len(feature_cols),
        "psi_by_feature": psi_vals,
        "drifted_features": drifted,
        "share_of_drifted_columns": round(
            len(drifted) / max(len(feature_cols), 1), 4
        ),
    }

    os.makedirs("metrics", exist_ok=True)
    with open("metrics/drift.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(
        json.dumps(
            {
                "n_numeric_features": summary["n_numeric_features"],
                "drifted_features": summary["drifted_features"],
                "share_of_drifted_columns": summary["share_of_drifted_columns"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()