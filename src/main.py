"""End-to-end housing price pipeline with CSV ingest, SQLite persistence, SQL insights, and ML training."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA = BASE_DIR / "data" / "raw" / "housing_sample.csv"
PROCESSED_DATA = BASE_DIR / "data" / "processed" / "clean_listings.csv"
DB_PATH = BASE_DIR / "housing.db"
MODEL_PATH = BASE_DIR / "models" / "price_model.pkl"
SEED = 42


def load_data(source: Path = RAW_DATA) -> pd.DataFrame:
    """Load the raw housing CSV and ensure expected columns exist."""
    if not source.exists():
        raise FileNotFoundError(f"Could not find dataset at {source}")
    df = pd.read_csv(source)
    expected = {
        "listing_id",
        "city",
        "neighborhood",
        "rooms",
        "size_sqm",
        "floor",
        "year_built",
        "distance_metro_km",
        "has_elevator",
        "has_balcony",
        "latitude",
        "longitude",
        "price",
    }
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean obvious issues and derive helper features."""
    clean = df.copy()
    clean["has_elevator"] = clean["has_elevator"].astype(bool)
    clean["has_balcony"] = clean["has_balcony"].astype(bool)
    clean["building_age"] = 2025 - clean["year_built"]
    clean["price_per_sqm"] = clean["price"] / clean["size_sqm"].replace(0, np.nan)
    clean["price_per_sqm"].fillna(clean["price_per_sqm"].median(), inplace=True)
    clean.sort_values("listing_id", inplace=True)
    clean.to_csv(PROCESSED_DATA, index=False)
    return clean


def upsert_sqlite(df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    """Persist processed listings into a lightweight SQLite database."""
    with sqlite3.connect(db_path) as conn:
        df.to_sql("listings", conn, if_exists="replace", index=False)
        conn.commit()


def run_sql_insights(db_path: Path = DB_PATH) -> Dict[str, pd.DataFrame]:
    """Execute a handful of useful SQL aggregations for reporting."""
    queries = {
        "avg_price_by_city": """
            SELECT city, ROUND(AVG(price)) AS avg_price, COUNT(*) AS listings
            FROM listings
            GROUP BY city
            ORDER BY avg_price DESC
        """,
        "price_by_rooms": """
            SELECT rooms, ROUND(AVG(price)) AS avg_price, COUNT(*) AS listings
            FROM listings
            GROUP BY rooms
            ORDER BY rooms
        """,
        "elevator_vs_price": """
            SELECT has_elevator, ROUND(AVG(price)) AS avg_price, COUNT(*) AS listings
            FROM listings
            GROUP BY has_elevator
        """,
    }
    results: Dict[str, pd.DataFrame] = {}
    with sqlite3.connect(db_path) as conn:
        for name, query in queries.items():
            results[name] = pd.read_sql_query(query, conn)
    return results


def train_model(df: pd.DataFrame) -> Dict[str, float]:
    """Train a baseline RandomForest model and save it to disk."""
    features = [
        "city",
        "neighborhood",
        "rooms",
        "size_sqm",
        "floor",
        "distance_metro_km",
        "has_elevator",
        "has_balcony",
        "latitude",
        "longitude",
        "building_age",
    ]
    target = "price"

    X = df[features]
    y = df[target]

    numeric_features = [
        "rooms",
        "size_sqm",
        "floor",
        "distance_metro_km",
        "latitude",
        "longitude",
        "building_age",
    ]
    categorical_features = ["city", "neighborhood", "has_elevator", "has_balcony"]

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=250,
        max_depth=12,
        random_state=SEED,
    )

    pipeline = Pipeline(
        steps=[("preprocessor", preprocessor), ("model", model)]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED
    )
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "mae": float(mean_absolute_error(y_test, preds)),
        "r2": float(r2_score(y_test, preds)),
    }

    joblib.dump(pipeline, MODEL_PATH)
    return metrics


def print_report(sql_results: Dict[str, pd.DataFrame], metrics: Dict[str, float]) -> None:
    """Pretty-print SQL summaries and model metrics to the console."""
    print("SQL insights:\n" + "-" * 40)
    for name, df in sql_results.items():
        print(f"\n{name}:")
        print(df.to_string(index=False))

    print("\nModel metrics:\n" + "-" * 40)
    for metric, value in metrics.items():
        print(f"{metric.upper()}: {value:,.0f}" if metric != "r2" else f"R^2: {value:.3f}")


def main() -> None:
    df_raw = load_data()
    df_clean = preprocess_data(df_raw)
    upsert_sqlite(df_clean)
    sql_results = run_sql_insights()
    metrics = train_model(df_clean)
    print_report(sql_results, metrics)


if __name__ == "__main__":
    main()
