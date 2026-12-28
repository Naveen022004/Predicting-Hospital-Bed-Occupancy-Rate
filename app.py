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
    "Staffed All Beds", "Staffed ICU Beds", "Licensed All Beds",
    "ICU Bed Occupancy Rate", "Population", "Population (20+)", "Population (65+)",
]
CATEGORICAL_FEATURES = ["State", "County Name", "ICU Bed Source"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "All Bed Occupancy Rate"


@st.cache_resource(show_spinner="Preparing the hospital occupancy model...")
def load_model():
    """Train from the repository dataset and cache the fitted pipeline."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError("Dataset.csv was not found in the repository root.")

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
    page_title="Hospital Occupancy | CareCapacity",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f5f7fb; }
    [data-testid="stHeader"] { background: rgba(245,247,251,0.92); }
    [data-testid="stSidebar"] { background: #101d35; }
    [data-testid="stSidebar"] * { color: #e8eef9; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #bdc9dc; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }
    .hero {
        background: linear-gradient(120deg, #142747 0%, #1e4771 65%, #246b83 100%);
        padding: 2rem 2.2rem; border-radius: 22px; color: white; margin-bottom: 1.25rem;
        box-shadow: 0 12px 32px rgba(18,43,75,.13);
    }
    .hero-kicker { color: #a9d9e6; font-size: .76rem; font-weight: 800; letter-spacing: .13em; text-transform: uppercase; }
    .hero h1 { color: white; font-size: clamp(1.8rem, 3vw, 2.55rem); margin: .35rem 0 .45rem; font-weight: 800; }
    .hero p { color: #d9e5f3; font-size: 1rem; margin: 0; max-width: 760px; }
    .section-card {
        background: white; border: 1px solid #e6ebf2; border-radius: 17px;
        padding: 1.1rem 1.25rem; margin: .45rem 0 1rem;
    }
    .section-eyebrow { color: #47718c; font-size: .72rem; font-weight: 800; letter-spacing: .1em; text-transform: uppercase; }
    .section-title { color: #172b46; font-size: 1.15rem; font-weight: 800; margin: .15rem 0 .2rem; }
    .section-copy { color: #68788e; font-size: .88rem; margin: 0; }
    div[data-testid="stForm"] {
        background: white; border: 1px solid #e6ebf2; border-radius: 18px;
        padding: 1.25rem 1.4rem 1rem;
    }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e6ebf2; border-radius: 15px;
        padding: 1rem 1.1rem; box-shadow: 0 4px 14px rgba(24,45,73,.035);
    }
    div[data-testid="stMetricLabel"] { color: #64748b; font-weight: 600; }
    div[data-testid="stMetricValue"] { color: #172b46; font-weight: 800; }
    .result-panel {
        background: white; border: 1px solid #e4eaf2; border-radius: 20px;
        padding: 1.35rem 1.5rem; margin-top: .8rem;
    }
    .result-label { color: #61748a; font-size: .78rem; font-weight: 800; letter-spacing: .09em; text-transform: uppercase; }
    .result-value { color: #173858; font-size: 2.8rem; line-height: 1.15; font-weight: 800; margin: .25rem 0; }
    .muted { color: #718096; font-size: .86rem; }
    div[data-testid="stFormSubmitButton"] > button {
        border-radius: 11px; font-weight: 700; min-height: 2.8rem;
    }
    [data-testid="stAlert"] { border-radius: 12px; }
    hr { border-color: #e7edf4; }
    @media (max-width: 700px) {
        .block-container { padding: 1rem .8rem 2rem; }
        .hero { padding: 1.35rem; border-radius: 16px; }
        div[data-testid="stForm"] { padding: .9rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🏥 CareCapacity")
    st.caption("Hospital capacity insights")
    st.divider()
    st.markdown("### About this tool")
    st.write(
        "Explore an estimated overall bed occupancy rate using hospital capacity, "
        "ICU utilization, demographic, and location inputs."
    )
    st.markdown("### Model at a glance")
    st.markdown("- Gradient Boosting Regressor")
    st.markdown("- Numeric + categorical preprocessing")
    st.markdown("- Model trained from the included dataset")
    st.divider()
    st.caption("Educational prototype • Not a live hospital monitoring system")

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Healthcare analytics · Machine learning</div>
      <h1>Hospital Bed Occupancy Predictor</h1>
      <p>Estimate overall bed occupancy from hospital capacity, ICU utilization, and
      demographic information — with a clear view of the model's output.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Educational decision-support prototype only. Predictions are not medical advice "
    "and must not be used for clinical decisions, staffing, or real-world bed allocation "
    "without independent validation.",
    icon="⚠️",
)

try:
    model, training_rows = load_model()
except Exception as exc:
    st.error(f"Unable to prepare the prediction model: {exc}")
    with st.expander("Technical details"):
        st.exception(exc)
    st.stop()

st.caption(f"Model ready · Trained from {training_rows:,} valid records in Dataset.csv")

st.markdown(
    """
    <div class="section-card">
      <div class="section-eyebrow">Step 1 · Configure a scenario</div>
      <div class="section-title">Hospital and population details</div>
      <p class="section-copy">Enter the values for the hospital and its surrounding population.
      The model uses all fields below to generate one estimate.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("occupancy_prediction_form"):
    st.markdown("#### 🛏️ Hospital capacity")
    capacity_col, icu_col = st.columns(2)
    with capacity_col:
        staffed_all = st.number_input(
            "Staffed all beds", min_value=0.0, value=100.0, step=1.0,
            help="Number of beds currently staffed and available.",
        )
        licensed_all = st.number_input(
            "Licensed all beds", min_value=0.0, value=120.0, step=1.0,
            help="Total number of beds the hospital is licensed to operate.",
        )
    with icu_col:
        staffed_icu = st.number_input(
            "Staffed ICU beds", min_value=0.0, value=15.0, step=1.0,
            help="Number of staffed intensive-care beds.",
        )
        icu_rate = st.slider(
            "ICU bed occupancy rate", min_value=0.0, max_value=1.0,
            value=0.65, step=0.01, format="%.2f",
            help="Enter as a fraction: 0.65 represents 65%.",
        )

    st.divider()
    st.markdown("#### 👥 Population profile")
    pop1, pop2, pop3 = st.columns(3)
    with pop1:
        population = st.number_input("Total population", min_value=0.0, value=50000.0, step=100.0)
    with pop2:
        population_20 = st.number_input("Population aged 20+", min_value=0.0, value=38000.0, step=100.0)
    with pop3:
        population_65 = st.number_input("Population aged 65+", min_value=0.0, value=8000.0, step=100.0)

    st.divider()
    st.markdown("#### 📍 Location and data source")
    loc1, loc2, loc3 = st.columns(3)
    with loc1:
        state = st.text_input("State code", value="CA", max_chars=10)
    with loc2:
        county = st.text_input("County name", value="Los Angeles")
    with loc3:
        source = st.text_input("ICU bed source", value="Facility aggregation")

    submitted = st.form_submit_button(
        "Generate occupancy estimate →", type="primary", use_container_width=True
    )

if submitted:
    if licensed_all and staffed_all > licensed_all:
        st.warning("Staffed all beds is greater than licensed all beds. Please verify these inputs.")
    elif staffed_icu > staffed_all:
        st.warning("Staffed ICU beds cannot exceed the total number of staffed beds. Please verify the inputs.")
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
            display_rate = prediction * 100
            bounded_rate = float(np.clip(prediction, 0.0, 1.0))

            st.markdown("---")
            st.markdown(
                """
                <div class="section-card">
                  <div class="section-eyebrow">Step 2 · Model output</div>
                  <div class="section-title">Occupancy estimate</div>
                  <p class="section-copy">The following result is generated by the trained regression model
                  from the scenario you submitted.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            result_col, context_col = st.columns([1.15, 1])
            with result_col:
                st.markdown(
                    f"""
                    <div class="result-panel">
                      <div class="result-label">Estimated all-bed occupancy</div>
                      <div class="result-value">{display_rate:.1f}%</div>
                      <div class="muted">Raw model output: {prediction:.4f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(bounded_rate, text=f"Visual scale · {bounded_rate:.1%}")
            with context_col:
                st.metric("Staffed bed capacity", f"{staffed_all:,.0f}")
                st.metric("ICU occupancy input", f"{icu_rate:.1%}")
                st.metric("Training records", f"{training_rows:,}")

            if prediction < 0 or prediction > 1:
                st.warning(
                    "The raw model estimate is outside the 0–100% range. "
                    "The progress bar is clipped for display only; the prediction itself is not changed."
                )
            elif prediction >= 0.85:
                st.warning(
                    "High model estimate (85% or above). This is not a live operational alert "
                    "and should not be used to make staffing or care decisions."
                )
            elif prediction >= 0.70:
                st.info(
                    "The model estimate is between 70% and 85%. Interpret it cautiously "
                    "and validate against current, authoritative hospital data."
                )
            else:
                st.success(
                    "The model estimate is below the 70% display threshold. "
                    "This does not establish that capacity is available."
                )

            with st.expander("View submitted scenario"):
                st.dataframe(row, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error("The prediction could not be generated. Please review the inputs and try again.")
            with st.expander("Technical details"):
                st.exception(exc)
else:
    st.markdown(
        """
        <div class="section-card">
          <div class="section-eyebrow">Ready when you are</div>
          <div class="section-title">Your prediction will appear here</div>
          <p class="section-copy">Complete the scenario above and select
          <strong>Generate occupancy estimate</strong> to view the model output.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with st.expander("How to interpret this estimate"):
    st.markdown(
        """
        - The percentage is the regression model's estimate of the **All Bed Occupancy Rate** target.
        - The progress bar is a visual aid bounded to 0–100%; it does not alter the raw prediction.
        - The 70% and 85% messages are display thresholds, not validated clinical or operational thresholds.
        - The model is trained on the repository dataset and does not connect to live hospital systems.
        - Predictions require independent evaluation before any real-world use.
        """
    )

with st.expander("Model and methodology"):
    st.markdown(
        """
        **Estimator:** GradientBoostingRegressor with random_state=42.

        **Numeric preprocessing:** median imputation followed by standard scaling.

        **Categorical preprocessing:** most-frequent-value imputation followed by one-hot encoding.
        Unseen categories are ignored by the encoder.

        **Target:** All Bed Occupancy Rate.

        The model is fitted from Dataset.csv and cached for the current Streamlit process.
        """
    )

st.divider()
st.caption(
    "CareCapacity · Hospital Bed Occupancy Predictor · Educational ML prototype · "
    "Not intended for clinical or operational decision-making."
)
