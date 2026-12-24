from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Dataset.csv"

NUMERIC_FEATURES = [
    "Staffed All Beds",
    "Staffed ICU Beds",
    "Licensed All Beds",
    "ICU Bed Occupancy Rate",
    "Population",
    "Population (20+)",
    "Population (65+)",
]
CATEGORICAL_FEATURES = ["State", "County Name", "ICU Bed Source"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "All Bed Occupancy Rate"


@st.cache_resource(show_spinner="Preparing the hospital occupancy prediction model...")
def load_model():
    """Train from the repository dataset; avoids stale/incompatible pickle files."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            "Dataset.csv was not found. Ensure it is committed in the repository root."
        )

    data = pd.read_csv(DATA_PATH)
    missing = [column for column in FEATURES + [TARGET] if column not in data.columns]
    if missing:
        raise ValueError("Dataset.csv is missing required columns: " + ", ".join(missing))

    data = data[FEATURES + [TARGET]].copy()
    for column in NUMERIC_FEATURES + [TARGET]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=[TARGET])
    if len(data) < 10:
        raise ValueError("The dataset needs at least 10 rows with a valid occupancy target.")

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    model = Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", GradientBoostingRegressor(random_state=42)),
    ])
    model.fit(data[FEATURES], data[TARGET])
    return model, len(data)


st.set_page_config(
    page_title="Hospital Bed Occupancy Predictor",
    page_icon="🏥",
    layout="wide",
)

st.title("🏥 Hospital Bed Occupancy Predictor")
st.write(
    "Estimate overall hospital bed occupancy from hospital capacity, ICU, "
    "and demographic information."
)
st.info(
    "Educational decision-support prototype only. Do not use its predictions "
    "for clinical decisions or real-world bed allocation without independent validation."
)

try:
    model, training_rows = load_model()
    st.caption(f"Prediction model trained from {training_rows:,} valid dataset records.")
except Exception as exc:
    st.error(f"Unable to prepare the prediction model: {exc}")
    st.stop()

with st.form("occupancy_prediction_form"):
    st.subheader("Hospital capacity")
    left, right = st.columns(2)
    with left:
        staffed_all = st.number_input("Staffed all beds", min_value=0.0, value=100.0, step=1.0)
        licensed_all = st.number_input("Licensed all beds", min_value=0.0, value=120.0, step=1.0)
        staffed_icu = st.number_input("Staffed ICU beds", min_value=0.0, value=15.0, step=1.0)
        icu_rate = st.number_input(
            "ICU bed occupancy rate (0–1)", min_value=0.0, max_value=1.0,
            value=0.65, step=0.01, format="%.2f",
        )
    with right:
        population = st.number_input("Total population", min_value=0.0, value=50000.0, step=100.0)
        population_20 = st.number_input("Population aged 20+", min_value=0.0, value=38000.0, step=100.0)
        population_65 = st.number_input("Population aged 65+", min_value=0.0, value=8000.0, step=100.0)

    st.subheader("Location and data source")
    c1, c2, c3 = st.columns(3)
    with c1:
        state = st.text_input("State code", value="CA", max_chars=10)
    with c2:
        county = st.text_input("County name", value="Los Angeles")
    with c3:
        source = st.text_input("ICU bed source", value="Facility aggregation")

    submitted = st.form_submit_button("Predict occupancy", type="primary", use_container_width=True)

if submitted:
    if licensed_all and staffed_all > licensed_all:
        st.warning("Staffed all beds is greater than licensed all beds. Please verify these inputs.")
    elif population_20 > population or population_65 > population:
        st.error("Age-group population cannot be greater than total population.")
    elif not state.strip() or not county.strip() or not source.strip():
        st.error("Please enter a state code, county name, and ICU bed source.")
    else:
        row = pd.DataFrame([{
            "Staffed All Beds": staffed_all,
            "Staffed ICU Beds": staffed_icu,
            "Licensed All Beds": licensed_all,
            "ICU Bed Occupancy Rate": icu_rate,
            "Population": population,
            "Population (20+)": population_20,
            "Population (65+)": population_65,
            "State": state.strip(),
            "County Name": county.strip(),
            "ICU Bed Source": source.strip(),
        }], columns=FEATURES)
        try:
            prediction = float(model.predict(row)[0])
            # The training target is a rate. Keep the raw value visible while
            # bounding the progress visualization to its meaningful range.
            st.subheader("Predicted all-bed occupancy")
            st.metric("Estimated occupancy rate", f"{prediction:.1%}")
            st.progress(float(np.clip(prediction, 0.0, 1.0)))
            if prediction >= 0.85:
                st.warning("The estimate is high. This is a model output, not an operational alert.")
            elif prediction >= 0.70:
                st.info("The estimate indicates moderately high occupancy.")
            else:
                st.success("The estimate is below the 70% display threshold.")
            st.caption(f"Raw model output: {prediction:.4f}")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
