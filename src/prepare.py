import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder

from features import (
    BINARY_MAPS, RATING_COLS,
    add_zero_indicators, add_aggregates,
    fill_zero_ratings, compute_medians,
    encode_binary, drop_service_columns,
)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def prepare(train: pd.DataFrame, test: pd.DataFrame):
    train = drop_service_columns(train)
    test = drop_service_columns(test)

    train = add_zero_indicators(train)
    test = add_zero_indicators(test)

    medians = compute_medians(train)
    train = fill_zero_ratings(train, medians)
    test = fill_zero_ratings(test, medians)

    train = add_aggregates(train)
    test = add_aggregates(test)

    train = encode_binary(train, BINARY_MAPS)
    test = encode_binary(test, BINARY_MAPS)

    enc = OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)
    enc.fit(train[['Class']])

    def apply_ohe(df):
        encoded = pd.DataFrame(
            enc.transform(df[['Class']]),
            columns=enc.get_feature_names_out(['Class']),
            index=df.index,
        )
        return pd.concat([df, encoded], axis=1).drop(columns=['Class'])

    train = apply_ohe(train)
    test = apply_ohe(test)

    assert list(train.columns) == list(test.columns), "Колонки train и test расходятся"
    return train, test, medians, enc


if __name__ == "__main__":
    train = pd.read_csv(RAW_DIR / "train.csv")
    test = pd.read_csv(RAW_DIR / "test.csv")

    print("Исходные размеры:", train.shape, test.shape)
    print("Пропуски (train):")
    print(train.isna().sum()[train.isna().sum() > 0])
    print("Баланс (train):")
    print(train['satisfaction'].value_counts(normalize=True).round(3))
    print("Доля нулей в рейтингах (train):")
    print((train[RATING_COLS] == 0).mean().sort_values(ascending=False).round(3))

    train_p, test_p, medians, enc = prepare(train, test)

    train_p.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test_p.to_csv(PROCESSED_DIR / "test.csv", index=False)

    joblib.dump(
        {'encoder': enc, 'medians': medians, 'rating_cols': RATING_COLS},
        MODELS_DIR / "preprocessor.pkl",
    )

    print("\nПосле обработки:", train_p.shape, test_p.shape)
    print("Признаков:", train_p.shape[1])
    print("Артефакт preprocessor.pkl сохранён")