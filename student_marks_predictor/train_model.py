"""Generate student data, compare regression models, and save the best model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "student_data.csv"
MODEL_PATH = PROJECT_DIR / "student_model.pkl"
FEATURE_COLUMNS = [
    "study_hours",
    "previous_marks",
    "attendance_percentage",
    "sleep_hours",
    "practice_tests",
]
TARGET_COLUMN = "exam_marks"


def generate_sample_data(
    output_path: Path = DATA_PATH, records: int = 300, random_state: int = 42
) -> pd.DataFrame:
    """Create a reproducible synthetic dataset with realistic feature ranges."""
    rng = np.random.default_rng(random_state)
    study_hours = rng.uniform(0.5, 8.0, records)
    previous_marks = rng.uniform(25.0, 95.0, records)
    attendance = rng.uniform(50.0, 100.0, records)
    sleep_hours = np.clip(rng.normal(7.2, 1.1, records), 4.0, 10.0)
    practice_tests = rng.integers(0, 13, records)

    # A mild diminishing-return effect keeps the synthetic relationship plausible.
    study_contribution = 7.0 * np.sqrt(study_hours)
    practice_contribution = 1.8 * np.sqrt(practice_tests)
    noise = rng.normal(0.0, 4.5, records)
    marks = (
        5.0
        + study_contribution
        + 0.38 * previous_marks
        + 0.12 * attendance
        + 1.5 * sleep_hours
        + practice_contribution
        + noise
    )
    marks = np.clip(marks, 0.0, 100.0)

    data = pd.DataFrame(
        {
            "study_hours": study_hours,
            "previous_marks": previous_marks,
            "attendance_percentage": attendance,
            "sleep_hours": sleep_hours,
            "practice_tests": practice_tests,
            TARGET_COLUMN: marks,
        }
    ).round(2)

    # Add a small number of missing input values to demonstrate imputation.
    missing_count = max(1, int(records * 0.015))
    for column in FEATURE_COLUMNS:
        rows = rng.choice(records, size=missing_count, replace=False)
        data.loc[rows, column] = np.nan

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    return data


def _build_pipeline(regressor: Any) -> Pipeline:
    """Build a consistent preprocessing and regression pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", regressor),
        ]
    )


def train_and_save_model(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    random_state: int = 42,
) -> dict[str, Any]:
    """Clean the dataset, evaluate both regressors, and persist the winner."""
    if not data_path.exists():
        print(f"Dataset not found; generating it at {data_path}")
        generate_sample_data(data_path, random_state=random_state)

    data = pd.read_csv(data_path)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = sorted(set(required_columns) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")

    data = data[required_columns].drop_duplicates().copy()
    for column in required_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=[TARGET_COLUMN])
    if len(data) < 10:
        raise ValueError("At least 10 valid, non-duplicate records are required to train.")

    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=random_state
    )

    candidate_models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regression": RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    metrics: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, Pipeline] = {}
    for name, regressor in candidate_models.items():
        pipeline = _build_pipeline(regressor)
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        fitted_models[name] = pipeline
        metrics[name] = {
            "MAE": float(mean_absolute_error(y_test, predictions)),
            "MSE": float(mean_squared_error(y_test, predictions)),
            "R2": float(r2_score(y_test, predictions)),
        }

    best_model_name = max(
        metrics,
        key=lambda name: (metrics[name]["R2"], -metrics[name]["MAE"]),
    )
    bundle = {
        "model": fitted_models[best_model_name],
        "model_name": best_model_name,
        "metrics": metrics,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "training_records": int(len(data)),
        "test_records": int(len(x_test)),
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)

    print(f"Saved dataset: {data_path} ({len(data)} usable records)")
    print(f"Saved best model: {best_model_name} -> {model_path}")
    print("\nTest-set performance:")
    print(pd.DataFrame(metrics).T.to_string(float_format=lambda value: f"{value:.3f}"))
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the sample student dataset and train the prediction model."
    )
    parser.add_argument(
        "--generate-data",
        action="store_true",
        help="Regenerate student_data.csv before training.",
    )
    parser.add_argument(
        "--generate-data-only",
        action="store_true",
        help="Regenerate student_data.csv without training a model.",
    )
    args = parser.parse_args()

    if args.generate_data_only:
        data = generate_sample_data(DATA_PATH)
        print(f"Generated {len(data)} sample records at {DATA_PATH}")
        return
    if args.generate_data or not DATA_PATH.exists():
        generate_sample_data(DATA_PATH)
    train_and_save_model(DATA_PATH, MODEL_PATH)


if __name__ == "__main__":
    main()
