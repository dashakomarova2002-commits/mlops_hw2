import os
import sys
import time
import json
import logging

# Добавляем папку src в sys.path (работает и локально, и в Docker: /app/src)
sys.path.append(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Response, HTTPException
from pydantic import BaseModel
from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

from features import (
    RATING_COLS,
    BINARY_MAPS,
    add_zero_indicators,
    add_aggregates,
    fill_zero_ratings,
    encode_binary,
    drop_service_columns,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("airline-service")

# ---------- Prometheus метрики ----------
PREDICTIONS = Counter(
    "predictions_total",
    "Total predictions",
    ["predicted_class"],
)
LATENCY = Histogram(
    "prediction_latency_seconds",
    "Prediction latency in seconds",
    buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0],
)
ERRORS = Counter(
    "request_errors_total",
    "Total request errors",
    ["status"],
)

# ---------- Загрузка модели и препроцессора ----------
bundle = joblib.load("models/airline_model.pkl")
model = bundle["model"]
preprocessor = bundle["preprocessor"]
feature_names = bundle["features"]
model_name = bundle.get("model_name", "HistGradientBoosting")

# Бинарные маппинги без целевой переменной satisfaction
_BIN = {k: v for k, v in BINARY_MAPS.items() if k != "satisfaction"}

# Значения по умолчанию для отсутствующих полей запроса
_DEFAULTS = {
    "Age": 30,
    "Flight Distance": 1000,
    "Departure Delay in Minutes": 0,
    "Gender": "Male",
    "Customer Type": "Loyal Customer",
    "Type of Travel": "Business travel",
    "Class": "Business",
}
for c in RATING_COLS:
    _DEFAULTS[c] = 3


def raw_to_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Повторяет feature engineering из src/features.py для сырого запроса."""
    df = df_raw.copy()

    # Заполняем отсутствующие поля разумными значениями по умолчанию
    for col, val in _DEFAULTS.items():
        if col not in df.columns:
            df[col] = val

    df = drop_service_columns(df)
    df = add_zero_indicators(df)
    df = add_aggregates(df)
    df = encode_binary(df, _BIN)
    df = fill_zero_ratings(df, preprocessor["medians"])

    # One-hot для Class по списку feature_names
    # (в OneHotEncoder был drop='first', поэтому Business отброшен,
    #  остаются Class_Eco и Class_Eco Plus)
    if "Class" in df.columns:
        for col in feature_names:
            if col.startswith("Class_"):
                cat = col[len("Class_"):]
                df[col] = (df["Class"] == cat).astype(np.int8)
        df = df.drop(columns=["Class"])

    # Приводим колонки к порядку и набору, который ждёт модель (41 признак)
    return df.reindex(columns=feature_names, fill_value=0)


app = FastAPI(
    title="Airline Satisfaction Predictor",
    version="1.0",
    description="MLOps service for predicting airline passenger satisfaction",
)


class PredictPayload(BaseModel):
    features: dict


class FeedbackPayload(BaseModel):
    prediction: int
    true_label: int
    request_id: str | None = None
    timestamp: str | None = None
    model_version: str | None = None
    features: dict | None = None


@app.post("/predict")
def predict(payload: PredictPayload):
    start = time.time()
    try:
        X = raw_to_features(pd.DataFrame([payload.features]))
        pred = int(model.predict(X)[0])
        proba = float(model.predict_proba(X)[0][1])

        latency = time.time() - start
        LATENCY.observe(latency)
        PREDICTIONS.labels(predicted_class=str(pred)).inc()

        logger.info(
            json.dumps(
                {
                    "event": "prediction",
                    "model": model_name,
                    "prediction": pred,
                    "probability": round(proba, 4),
                    "latency_ms": round(latency * 1000, 2),
                },
                ensure_ascii=False,
            )
        )
        return {
            "prediction": pred,
            "probability": proba,
            "model": model_name,
        }
    except Exception as e:
        ERRORS.labels(status="500").inc()
        logger.exception("prediction_error")
        raise HTTPException(
            status_code=500, detail=f"{type(e).__name__}: {e}"
        )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": model_name,
        "n_features": len(feature_names),
    }


@app.get("/metrics")
def metrics():
    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.post("/feedback")
def feedback(p: FeedbackPayload):
    try:
        os.makedirs("feedback", exist_ok=True)
        ts = p.timestamp or time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        )
        model_version = p.model_version or model_name
        request_id = p.request_id or ""

        with open("feedback/feedback.csv", "a", encoding="utf-8") as f:
            f.write(
                f"{request_id},{ts},{model_version},{p.prediction},{p.true_label}\n"
            )

        if p.features is not None:
            with open(
                "feedback/features.jsonl", "a", encoding="utf-8"
            ) as ff:
                ff.write(
                    json.dumps(
                        {
                            "request_id": request_id,
                            "timestamp": ts,
                            "features": p.features,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        return {"status": "recorded"}
    except Exception as e:
        ERRORS.labels(status="500").inc()
        logger.exception("feedback_error")
        raise HTTPException(
            status_code=500, detail=f"{type(e).__name__}: {e}"
        )