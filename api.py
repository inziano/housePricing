import os
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, Request
from mlflow import MlflowClient
from pydantic import BaseModel, ConfigDict, Field, field_validator

# Default to the database next to this file, wherever the server is started from
DEFAULT_DB = Path(__file__).resolve().parent / "mlflow.db"
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{DEFAULT_DB}")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "HousePricingModel")

NUM_COLS = ["bed", "bath", "acre_lot", "house_size"]


class ListingInput(BaseModel):
    """Expected JSON body for a house listing sent to POST /predict."""

    model_config = ConfigDict(str_strip_whitespace=True)

    status: str = "for_sale"
    bed: float | None = Field(None, ge=0)
    bath: float | None = Field(None, ge=0)
    acre_lot: float | None = Field(None, ge=0)
    house_size: float | None = Field(None, ge=0)
    city: str = Field(min_length=1)
    state: str = Field(min_length=1)
    zip_code: str

    @field_validator("zip_code")
    @classmethod
    def normalize_zip(cls, value: str) -> str:
        """Format the ZIP code the same way as the training data."""
        zip_code = value.removesuffix(".0").split("-")[0]  # also drops a ZIP+4 suffix
        if not (zip_code.isdecimal() and len(zip_code) <= 5):
            raise ValueError("zip_code must be a US ZIP code, such as 07001")
        return zip_code.zfill(5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the current @champion model once at startup."""
    mlflow.set_tracking_uri(TRACKING_URI)
    # Pin the version, so responses report exactly which model is loaded
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version
    app.state.model_uri = f"models:/{MODEL_NAME}/{version}"
    app.state.model = mlflow.pyfunc.load_model(app.state.model_uri)
    yield


app = FastAPI(title="House Price Prediction API", lifespan=lifespan)


@app.post("/predict")
def predict_price(listing: ListingInput, request: Request):
    """Accept one house listing and return the predicted price in USD."""
    df = pd.DataFrame([listing.model_dump()])
    df[NUM_COLS] = df[NUM_COLS].astype(float)  # missing values become NaN

    state = request.app.state
    return {
        "predicted_price_usd": round(float(state.model.predict(df)[0]), 2),
        "model_uri": state.model_uri,
    }
