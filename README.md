# House Price MLOps

An end-to-end pipeline that predicts USA house prices. It trains several regression models, tracks them in MLflow, registers the best one, and serves it through a FastAPI endpoint and a Streamlit app.

## Project structure

```text
house-price-mlops/
├── .gitignore
├── data/realtor-data.csv
├── requirements.txt
├── pipeline.py   # Data preparation, hyperparameter tuning, best-model selection
├── dag.py        # Apache Airflow DAG
├── api.py        # FastAPI prediction service
└── ui.py         # Streamlit app (single listing and batch CSV)
```

## Data

Place the listings file at `data/realtor-data.csv` with these columns:

| Column | Role |
| --- | --- |
| `bed`, `bath`, `acre_lot`, `house_size` | Numeric features |
| `status`, `city`, `state`, `zip_code` | Categorical features |
| `price` | Target |

Rows priced outside `$10,000` to `$25,000,000` are removed. By default, `50,000` rows are sampled. Missing numbers are filled with the median, missing categories become `UNKNOWN`, and rare categories are grouped.

## Setup

Requires Python. Run all commands from the project folder.

```bash
python -m venv env
source env/bin/activate
pip install -r requirements.txt
```

In every new terminal, activate the environment again with `source env/bin/activate`.

## Train the models

### Option 1: with Airflow

After setup, start Airflow from the project folder:

```bash
source env/bin/activate
export AIRFLOW_HOME="$PWD/airflow_home"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
airflow standalone
```

1. Open `http://localhost:8080`.
2. Log in as `admin` with the password in `airflow_home/standalone_admin_password.txt`.
3. Switch on `house_price_pipeline` and trigger it.

The DAG has two tasks:

1. `tune_step` trains and logs the candidate models.
2. `select_best_step` registers the best one as `@champion`.

Press `Ctrl+C` to stop Airflow. To run the DAG once without the web page, set the same variables, then run:

```bash
airflow db migrate
airflow dags test house_price_pipeline
```

### Option 2: without Airflow

```bash
python -m pipeline.py
```

## Experiment tracking

The search space covers 8 combinations:

| Model | Parameters varied |
| --- | --- |
| Random forest | `n_estimators`: `50`, `100`; `max_depth`: `10`, `15` |
| Gradient boosting | `n_estimators`: `100`, `150`; `learning_rate`: `0.05`, `0.1`; `max_depth`: `4` |

Each run logs its hyperparameters, RMSE, MAE, $R^2$ and the trained model. Data is split 64% training, 16% validation and 20% test. The lowest validation RMSE wins, and test metrics are kept for reporting.

```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open `http://127.0.0.1:5000`.

## Serve predictions

Train a model first. Then start the API:

```bash
python -m uvicorn api:app --reload
```

Swagger UI is at `http://127.0.0.1:8000/docs`.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"bed": 4, "bath": 3, "acre_lot": 0.25, "house_size": 2400, "city": "Austin", "state": "Texas", "zip_code": "78704"}'
```

## Configuration

| Variable | Default |
| --- | --- |
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` (the API defaults to the file beside `api.py`) |
| `MLFLOW_MODEL_NAME` | `USARealEstateBestModel` (read by `api.py` and `ui.py`; `pipeline.py` sets it in code) |
| `HOUSE_PRICE_CSV_PATH` | `data/realtor-data.csv` (Airflow only) |
| `HOUSE_PRICE_SAMPLE_ROWS` | `50000`; `0` uses all rows (Airflow only) |
| `HOUSE_PRICE_PROJECT_ROOT` | Folder containing `dag.py` |
| `FASTAPI_PREDICT_URL` | `http://127.0.0.1:8000/predict` |
