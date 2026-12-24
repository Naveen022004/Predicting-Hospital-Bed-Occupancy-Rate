# 🏥 Hospital Bed Occupancy Rate Predictor

A Streamlit application that estimates the **All Bed Occupancy Rate** from hospital capacity, ICU, and demographic inputs using a scikit-learn Gradient Boosting regression pipeline.

> **Important:** This is an educational prototype. It is not a clinical tool and must not be used to make real-world patient-care, staffing, or bed-allocation decisions without independent validation.

## Run locally

Requires Python 3.12 or newer. The pinned deployment dependencies are compatible with Python 3.14.

```bash
git clone https://github.com/Naveen022004/Predicting-Hospital-Bed-Occupancy-Rate.git
cd Predicting-Hospital-Bed-Occupancy-Rate
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\\Scripts\\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install and launch:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Create or open the app connected to this repository.
3. Select branch `main` and set **Main file path** to `app.py`.
4. Deploy or reboot the app to install the updated dependencies.

Streamlit Community Cloud selects its Python version in the app's deployment settings. The `runtime.txt` file is only a runtime hint for hosting platforms that support it; it does not override the Python version selected by Streamlit Community Cloud.

Keep `Dataset.csv` in the repository root. The application trains and caches its model from this dataset at startup, so it does not depend on the committed `model.pkl` being compatible with the cloud Python environment.

## Features

- Gradient Boosting regression.
- Median imputation and standard scaling for numeric features.
- Most-frequent imputation and one-hot encoding for categorical features.
- Handles previously unseen state, county, and ICU source categories.
- Validates user inputs and displays the predicted occupancy rate.

## Model inputs

| Input | Description |
|---|---|
| Staffed All Beds | Number of staffed hospital beds |
| Staffed ICU Beds | Number of staffed ICU beds |
| Licensed All Beds | Number of licensed beds |
| ICU Bed Occupancy Rate | ICU occupancy rate, from 0 to 1 |
| Population | Total population |
| Population (20+) | Population aged 20 and above |
| Population (65+) | Population aged 65 and above |
| State | State code |
| County Name | County name |
| ICU Bed Source | Source of ICU bed information |

**Target:** `All Bed Occupancy Rate`.

## Project files

- `app.py` — Streamlit interface and cached model training.
- `Dataset.csv` — training dataset.
- `train_model.py` — optional local model training script that writes `model.pkl`.
- `model_pipeline.py` — legacy training entry point.
- `ML_Project.ipynb` — exploratory project notebook.
- `requirements.txt` — pinned Python 3.14-compatible deployment dependencies.
- `runtime.txt` — Python runtime hint for hosting platforms that support it.

## Train a local model file (optional)

```bash
python train_model.py
```

The Streamlit app trains from `Dataset.csv` itself and does not load this optional pickle file.

## Disclaimer

Predictions are estimates from historical data and may not generalize to a particular hospital or current conditions. Validate the dataset, model performance, and operational suitability before any real-world use.
