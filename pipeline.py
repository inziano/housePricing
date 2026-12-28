import os
import uuid

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Where MLflow saves its tracking database
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
# Name of the MLflow experiment (groups all our runs together)
EXPERIMENT_NAME = "usa_real_estate_price_prediction"
# Name of the registered model in MLflow's Model Registry
MODEL_NAME = "HousePricingModel"

# Input columns (features) and the column we want to predict (target)
NUM_COLS = ["bed", "bath", "acre_lot", "house_size"]
CAT_COLS = ["status", "city", "state", "zip_code"]
FEATURE_COLS = NUM_COLS + CAT_COLS
TARGET_COL = "price"

MIN_PRICE, MAX_PRICE = 10_000, 25_000_000
RANDOM_STATE = 42

# Candidate models and hyperparameters to compare
MODELS_TO_TRY = [
    ("rf_small", RandomForestRegressor(n_estimators=50, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)),
    ("rf_deeper", RandomForestRegressor(n_estimators=100, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1)),
    ("gbr_fast", GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=RANDOM_STATE)),
    ("gbr_slower_lr", GradientBoostingRegressor(n_estimators=150, max_depth=5, learning_rate=0.05, random_state=RANDOM_STATE)),
]


def load_data(csv_path: str = "data/realtor-data.csv", sample_rows: int | None = 50_000):
    """Load and clean the listings, then return X_train, X_test, y_train, y_test."""
    df = pd.read_csv(
        csv_path,
        usecols=FEATURE_COLS + [TARGET_COL],  # fails early if a column is missing
        dtype={"zip_code": "string"},
    )

    # Keep valid prices only (between() also drops missing values)
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df[df[TARGET_COL].between(MIN_PRICE, MAX_PRICE)]

    # Sample after filtering so we get the requested number of rows (None = all)
    if sample_rows and len(df) > sample_rows:
        df = df.sample(n=sample_rows, random_state=RANDOM_STATE)
    df = df.copy()

    df[NUM_COLS] = df[NUM_COLS].apply(pd.to_numeric, errors="coerce")

    # Turn values such as "601.0" into "00601"
    df["zip_code"] = df["zip_code"].str.replace(r"\.0$", "", regex=True).str.zfill(5)
    df[CAT_COLS] = df[CAT_COLS].fillna("UNKNOWN").astype(str)

    # Hold out 20% as the final test set
    return train_test_split(
        df[FEATURE_COLS], df[TARGET_COL], test_size=0.2, random_state=RANDOM_STATE
    )


def build_pipeline(estimator) -> Pipeline:
    """Combine preprocessing and the model into a single object."""
    # Numbers: fill missing values with the median, then scale
    num_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Categories: mark missing values the same way load_data does, then one-hot
    # encode (rare values are grouped, unseen values don't raise an error)
    cat_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=25)),
    ])

    preprocessor = ColumnTransformer([
        ("num", num_steps, NUM_COLS),
        ("cat", cat_steps, CAT_COLS),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])


def evaluate(model, X, y, prefix: str) -> dict[str, float]:
    """Return RMSE, MAE and R2, with metric names starting with the prefix."""
    predictions = model.predict(X)
    return {
        f"{prefix}_rmse": float(np.sqrt(mean_squared_error(y, predictions))),
        f"{prefix}_mae": float(mean_absolute_error(y, predictions)),
        f"{prefix}_r2": float(r2_score(y, predictions)),
    }


def tune_models(csv_path: str = "data/realtor-data.csv", sample_rows: int | None = 50_000) -> str:
    """Train and log each candidate. Returns an ID for this batch of runs."""
    mlflow.set_tracking_uri(TRACKING_URI)
    experiment = mlflow.set_experiment(EXPERIMENT_NAME)

    X_train, X_test, y_train, y_test = load_data(csv_path, sample_rows)
    # Models are chosen on a validation set, so the test set stays unseen
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=RANDOM_STATE
    )

    batch_id = uuid.uuid4().hex

    for run_name, estimator in MODELS_TO_TRY:
        model_pipeline = build_pipeline(clone(estimator))

        with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=run_name):
            mlflow.set_tag("batch_id", batch_id)
            mlflow.log_param("model_name", run_name)
            mlflow.log_params(estimator.get_params())

            model_pipeline.fit(X_fit, y_fit)

            metrics = {
                **evaluate(model_pipeline, X_val, y_val, "val"),
                **evaluate(model_pipeline, X_test, y_test, "test"),
            }
            mlflow.log_metrics(metrics)
            # The tree models use types that MLflow 3 only saves if we list them as trusted
            mlflow.sklearn.log_model(
                model_pipeline,
                artifact_path="model",
                skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
            )

            print(
                f"[{run_name}] val RMSE=${metrics['val_rmse']:,.2f} | "
                f"val MAE=${metrics['val_mae']:,.2f} | val R2={metrics['val_r2']:.4f}"
            )

    return batch_id


def select_best_model(batch_id: str) -> str:
    """Register the batch's lowest validation RMSE run and label it @champion."""
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(f"Experiment '{EXPERIMENT_NAME}' not found. Run tune_models first.")

    best_runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"attributes.status = 'FINISHED' and tags.batch_id = '{batch_id}'",
        order_by=["metrics.val_rmse ASC"],
        max_results=1,
    )
    if not best_runs:
        raise RuntimeError(f"No finished runs found for batch {batch_id}.")
    best_run = best_runs[0]
    run_id = best_run.info.run_id

    version = mlflow.register_model(model_uri=f"runs:/{run_id}/model", name=MODEL_NAME)
    client.set_registered_model_alias(name=MODEL_NAME, alias="champion", version=version.version)

    champion_uri = f"models:/{MODEL_NAME}@champion"
    print(
        f"Winner: run={run_id} (test RMSE=${best_run.data.metrics['test_rmse']:,.2f}) "
        f"-> registered as {champion_uri}"
    )
    return champion_uri
