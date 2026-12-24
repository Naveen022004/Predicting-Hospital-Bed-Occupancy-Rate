"""Train the hospital bed occupancy model locally and save model.pkl."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Dataset.csv"
MODEL_PATH = ROOT / "model.pkl"

NUMERIC_FEATURES = [
    "Staffed All Beds", "Staffed ICU Beds", "Licensed All Beds",
    "ICU Bed Occupancy Rate", "Population", "Population (20+)", "Population (65+)",
]
CATEGORICAL_FEATURES = ["State", "County Name", "ICU Bed Source"]
TARGET = "All Bed Occupancy Rate"
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_pipeline():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocessing", preprocessor),
        ("regressor", GradientBoostingRegressor(random_state=42)),
    ])


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    df = df[FEATURES + [TARGET]].copy()
    for column in NUMERIC_FEATURES + [TARGET]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=[TARGET])
    if len(df) < 10:
        raise ValueError("At least 10 valid target rows are required.")
    model = build_pipeline()
    model.fit(df[FEATURES], df[TARGET])
    joblib.dump(model, MODEL_PATH)
    print(f"Model trained on {len(df):,} rows and saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
