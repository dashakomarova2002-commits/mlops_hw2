import pandas as pd
import numpy as np

RATING_COLS = [
    'Inflight wifi service', 'Departure/Arrival time convenient',
    'Ease of Online booking', 'Gate location', 'Food and drink',
    'Online boarding', 'Seat comfort', 'Inflight entertainment',
    'On-board service', 'Leg room service', 'Baggage handling',
    'Checkin service', 'Inflight service', 'Cleanliness',
]

BINARY_MAPS = {
    'Customer Type':   ('Loyal Customer', 'disloyal Customer'),
    'Type of Travel':  ('Business travel', 'Personal Travel'),
    'Gender':          ('Female', 'Male'),
    'satisfaction':    ('neutral or dissatisfied', 'satisfied'),
}

DROP_COLS = ['id', 'Unnamed: 0', 'Arrival Delay in Minutes']


def add_zero_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """0 в рейтинге = 'не пользовался услугой'. Создаём бинарные флаги."""
    df = df.copy()
    for col in RATING_COLS:
        df[f"{col}_not_rated"] = (df[col] == 0).astype(np.int8)
    return df


def add_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Осмысленные агрегаты по услугам."""
    df = df.copy()
    tmp = df[RATING_COLS].replace(0, np.nan)
    df['avg_service_rating'] = tmp.mean(axis=1).fillna(0)
    df['n_services_not_rated'] = (df[RATING_COLS] == 0).sum(axis=1)
    df['total_delay'] = df['Departure Delay in Minutes']
    df['distance_per_age'] = df['Flight Distance'] / df['Age'].clip(lower=1)
    df['business_business'] = (
        (df['Class'] == 'Business') & (df['Type of Travel'] == 'Business travel')
    ).astype(np.int8)
    return df


def fill_zero_ratings(df: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    """Заменяем 0 на медианы, посчитанные на train без нулей."""
    df = df.copy()
    for col in RATING_COLS:
        df[col] = df[col].replace(0, np.nan).fillna(medians[col])
    return df


def compute_medians(train: pd.DataFrame) -> pd.Series:
    """Медианы только по train, нули исключены."""
    return train[RATING_COLS].replace(0, np.nan).median()


def encode_binary(df: pd.DataFrame, maps: dict) -> pd.DataFrame:
    df = df.copy()
    for col, (zero, one) in maps.items():
        df[col] = df[col].map({zero: 0, one: 1})
    return df


def drop_service_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Удаляем id, Unnamed: 0 и избыточный Arrival Delay."""
    return df.drop(columns=DROP_COLS, errors='ignore')