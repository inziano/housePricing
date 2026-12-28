import os
import mlflow
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("FASTAPI_PREDICT_URL", "http://127.0.0.1:8000/predict")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "USARealEstateBestModel")
CHAMPION_URI = f"models:/{MODEL_NAME}@champion"


@st.cache_resource
def load_fallback_model():
    """Load the @champion model directly from MLflow if FastAPI isn't reachable."""
    mlflow.set_tracking_uri(TRACKING_URI)
    return mlflow.pyfunc.load_model(CHAMPION_URI)


def get_predictions(rows: list[dict]) -> list[float]:
    """Send listings to FastAPI /predict; fall back to local MLflow if API is down."""
    try:
        prices = []
        for row in rows:
            resp = requests.post(API_URL, json=row, timeout=10)
            resp.raise_for_status()
            prices.append(float(resp.json()["predicted_price_usd"]))
        return prices
    except requests.RequestException:
        model = load_fallback_model()
        preds = model.predict(pd.DataFrame(rows))
        return [round(float(p), 2) for p in preds]


st.title("USA House Price Predictor")
tab_single, tab_batch = st.tabs(["Single Listing", "Batch CSV"])

with tab_single:
    # Form for entering one house at a time
    with st.form("single_listing_form"):
        col1, col2 = st.columns(2)
        status = col1.selectbox("Status", ["for_sale", "ready_to_build"])
        bed = col1.number_input("Bedrooms", min_value=0, max_value=15, value=4)
        bath = col1.number_input("Bathrooms", min_value=0.0, max_value=15.0, value=3.0, step=0.5)
        acre_lot = col1.number_input("Lot Size (acres)", min_value=0.0, max_value=500.0, value=0.25, step=0.05)

        house_size = col2.number_input("House Size (sq ft)", min_value=0, max_value=25000, value=2400, step=50)
        city = col2.text_input("City", "Austin")
        state = col2.text_input("State", "Texas")
        zip_code = col2.text_input("ZIP Code", "78704")

        if st.form_submit_button("Predict Price"):
            listing = {
                "status": status,
                "bed": bed or None,
                "bath": bath or None,
                "acre_lot": acre_lot or None,
                "house_size": house_size or None,
                "city": city,
                "state": state,
                "zip_code": str(zip_code),
            }
            price = get_predictions([listing])[0]
            st.metric("Estimated Price", f"${price:,.2f}")

with tab_batch:
    # Upload a CSV file to score multiple unseen listings at once
    uploaded_csv = st.file_uploader("Upload listings CSV", type=["csv"])
    if uploaded_csv and st.button("Score CSV"):
        df = pd.read_csv(uploaded_csv)
        df["predicted_price_usd"] = get_predictions(df.to_dict(orient="records"))
        st.dataframe(df)
        st.download_button(
            "Download Predictions CSV",
            df.to_csv(index=False),
            file_name="predictions.csv",
            mime="text/csv",
        )
