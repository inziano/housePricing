import os
import sys
from datetime import datetime
from pathlib import Path

try:
    from airflow.sdk import dag, task  # Airflow 3
except ImportError:
    from airflow.decorators import dag, task  # Airflow 2

# Folder containing pipeline.py (defaults to this DAG file's folder)
PROJECT_DIR = Path(
    os.getenv("HOUSE_PRICE_PROJECT_ROOT", Path(__file__).parent)
).resolve()
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


@dag(
    dag_id="house_price_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule=None,      # Trigger manually from the CLI or UI
    catchup=False,      # Do not backfill past dates
    max_active_runs=1,  # Avoid two runs writing to the same SQLite database
)
def house_price_dag():
    @task
    def tune_step() -> str:
        """Train the candidate models and log them to MLflow."""
        os.chdir(PROJECT_DIR)  # so relative data and MLflow paths resolve here
        from pipeline import tune_models

        return tune_models(
            csv_path=os.getenv("HOUSE_PRICE_CSV_PATH", "data/realtor-data.csv"),
            # Set to 0 to use the full dataset
            sample_rows=int(os.getenv("HOUSE_PRICE_SAMPLE_ROWS", "50000")),
        )

    @task
    def select_best_step(batch_id: str) -> str:
        """Register the best model from this batch as @champion."""
        os.chdir(PROJECT_DIR)
        from pipeline import select_best_model

        return select_best_model(batch_id)

    # Passing the output to the next task also sets the task order
    select_best_step(tune_step())


house_price_dag()
