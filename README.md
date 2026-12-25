# 🏥 Hospital Bed Occupancy Rate Predictor

An interactive **machine-learning web application** that estimates a hospital's overall bed occupancy rate from hospital capacity, ICU utilization, and demographic information. Built with **Python, Streamlit, Pandas, and scikit-learn**.

<p align="center">
  <a href="https://predicting-hospital-bed-occupancy-rate-hffyzzxqgb9wile5uyb7dn.streamlit.app/"><strong>🚀 Open Live App</strong></a>
  &nbsp;•&nbsp;
  <a href="https://github.com/Naveen022004/Predicting-Hospital-Bed-Occupancy-Rate"><strong>View Source Code</strong></a>
</p>

> **Important:** This is an educational machine-learning prototype. Its predictions are not medical advice and must not be used for clinical decisions, staffing, or real-world bed allocation without rigorous independent validation.

---

## 📌 Project overview

Hospital bed occupancy is an important indicator of healthcare capacity. This project explores how structured hospital and demographic data can be used to estimate the **All Bed Occupancy Rate**.

Users enter hospital capacity details, ICU occupancy, population information, and location-related fields. The application prepares the input, passes it through a trained regression pipeline, and displays the estimated occupancy rate.

### What the application does

- Accepts hospital capacity, ICU, demographic, and location inputs.
- Trains a regression pipeline from the repository dataset.
- Handles missing numeric and categorical values through preprocessing.
- Encodes categorical inputs and handles previously unseen categories.
- Displays the predicted occupancy rate and a visual progress indicator.
- Caches the trained model during the Streamlit session.

## ✨ Features

| Feature | Description |
|---|---|
| Interactive dashboard | Browser-based interface built with Streamlit |
| Machine learning | Gradient Boosting Regressor |
| Data preprocessing | Median and most-frequent-value imputation |
| Feature transformation | Standard scaling and one-hot encoding |
| Unseen categories | Encoder ignores categories not seen during training |
| Input validation | Checks population relationships and required text fields |
| Prediction display | Shows the estimated occupancy as a percentage |
| Cached model | Reuses the trained model during the app session |

## 🧠 Machine-learning workflow

The application uses a scikit-learn `Pipeline` with a `ColumnTransformer` to keep preprocessing and prediction together.

```text
Dataset.csv
    │
    ▼
Select model features and target
    │
    ▼
Convert numeric columns and remove rows
with missing target values
    │
    ▼
Preprocessing
    ├── Numeric: median imputation → standard scaling
    └── Categorical: most-frequent imputation → one-hot encoding
    │
    ▼
Gradient Boosting Regressor
    │
    ▼
Trained prediction pipeline
    │
    ▼
Streamlit input form
    │
    ▼
Predicted All Bed Occupancy Rate
```

### Model details

| Component | Implementation |
|---|---|
| Learning task | Regression |
| Estimator | `GradientBoostingRegressor` |
| Random state | `42` |
| Numeric missing values | Median imputation |
| Numeric scaling | `StandardScaler` |
| Categorical missing values | Most-frequent imputation |
| Categorical encoding | `OneHotEncoder(handle_unknown="ignore")` |
| Target column | `All Bed Occupancy Rate` |

**Note:** No accuracy, MAE, or R² score is claimed here. Model performance should be reported only after a reproducible train/test evaluation.

## 📊 Input features

The model uses the following columns from `Dataset.csv`.

### Numeric features

| Feature | Meaning |
|---|---|
| Staffed All Beds | Number of staffed hospital beds |
| Staffed ICU Beds | Number of staffed intensive-care beds |
| Licensed All Beds | Number of licensed hospital beds |
| ICU Bed Occupancy Rate | ICU occupancy rate, represented from 0 to 1 |
| Population | Total population |
| Population (20+) | Population aged 20 and above |
| Population (65+) | Population aged 65 and above |

### Categorical features

| Feature | Meaning |
|---|---|
| State | State code |
| County Name | County name |
| ICU Bed Source | Source/category for ICU bed information |

**Prediction target:** `All Bed Occupancy Rate` — the overall hospital bed occupancy rate estimated by the regression model.

## 🛠️ Technology stack

- **Language:** Python
- **Web application:** Streamlit
- **Data processing:** Pandas, NumPy
- **Machine learning:** scikit-learn
- **Model persistence (optional local training):** Joblib
- **Numerical computing:** SciPy

## 🚀 Run the project locally

### 1. Clone the repository

```bash
git clone https://github.com/Naveen022004/Predicting-Hospital-Bed-Occupancy-Rate.git
cd Predicting-Hospital-Bed-Occupancy-Rate
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the Streamlit application

```bash
streamlit run app.py
```

Streamlit will provide a local URL (usually `http://localhost:8501`) where you can use the application.

## ☁️ Deployment

This project can be deployed using [Streamlit Community Cloud](https://share.streamlit.io/).

1. Sign in to Streamlit Community Cloud.
2. Connect your GitHub account if prompted.
3. Select this repository: `Naveen022004/Predicting-Hospital-Bed-Occupancy-Rate`.
4. Choose the `main` branch.
5. Set the main file path to `app.py`.
6. Ensure the deployment's Python version is compatible with the pinned packages in `requirements.txt`.
7. Deploy the application.

**Deployment note:** Keep `Dataset.csv` in the repository root. The Streamlit app trains its model from this dataset when the app starts; it does not need to load the optional `model.pkl` file.

## 📁 Repository structure

```text
Predicting-Hospital-Bed-Occupancy-Rate/
│
├── app.py                 # Streamlit interface and cached model training
├── Dataset.csv            # Dataset used to train the prediction model
├── train_model.py         # Optional script to train and save model.pkl
├── model_pipeline.py      # Additional/legacy model training entry point
├── ML_Project.ipynb       # Exploratory machine-learning notebook
├── requirements.txt       # Python package dependencies
├── runtime.txt            # Runtime hint for supported hosting platforms
└── README.md              # Project documentation
```

## 🧪 Optional: train and save a model file

The Streamlit application trains from `Dataset.csv` automatically. If you also want to generate a local serialized model file, run:

```bash
python train_model.py
```

This creates `model.pkl` in the project directory. The current Streamlit app does not load this file; it builds and caches its own pipeline from the dataset.

## 🔍 Validation and responsible use

Before using this model beyond a learning demonstration, consider:

- Evaluating it with a held-out test set or cross-validation.
- Reporting regression metrics such as MAE, RMSE, and R².
- Checking for data leakage and duplicate or time-related records.
- Testing how well it generalizes across hospitals, counties, and time periods.
- Reviewing dataset provenance, freshness, representativeness, and missing-data patterns.
- Assessing prediction errors with qualified healthcare and data-science professionals.

The displayed occupancy estimate is a model output, not a live hospital status, operational alert, or guarantee of future occupancy.

## 🔮 Possible future improvements

- Add a reproducible model evaluation and metrics report.
- Add exploratory data analysis and feature-importance visualizations.
- Compare Gradient Boosting with other regression algorithms.
- Add automated data-quality checks and dataset documentation.
- Improve monitoring for data drift and model performance.
- Add tests for preprocessing, input validation, and prediction behavior.

## 👨‍💻 Author

**Naveen Sindhu**

- GitHub: [@Naveen022004](https://github.com/Naveen022004)
- Repository: [Predicting-Hospital-Bed-Occupancy-Rate](https://github.com/Naveen022004/Predicting-Hospital-Bed-Occupancy-Rate)

## 📄 License

No license information is specified here. Check the repository for a `LICENSE` file before reusing, modifying, or distributing this project.
