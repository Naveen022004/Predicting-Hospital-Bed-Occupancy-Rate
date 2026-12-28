# 🏥 Hospital Bed Occupancy Rate Predictor

An interactive **machine-learning web application** that estimates a hospital's overall bed occupancy rate from hospital capacity, ICU utilization, and demographic information. Built with **Python, Streamlit, Pandas, NumPy, and scikit-learn**.

<p align="center">
  <a href="https://predicting-hospital-bed-occupancy-rate-hffyzzxqgb9wile5uyb7dn.streamlit.app/"><strong>🚀 Open Live App</strong></a>
  &nbsp;•&nbsp;
  <a href="https://github.com/Naveen022004/Predicting-Hospital-Bed-Occupancy-Rate"><strong>View Source Code</strong></a>
</p>

> **Important:** This is an educational machine-learning prototype. Predictions are not medical advice and must not be used for clinical decisions, staffing, or real-world bed allocation without rigorous independent validation.

---

## 📌 Project overview

Hospital bed occupancy is an important indicator of healthcare capacity. This project explores how structured hospital and demographic data can be used to estimate the **All Bed Occupancy Rate**.

The Streamlit dashboard collects hospital capacity, ICU occupancy, population, and location-related inputs. A fitted regression pipeline processes the submitted scenario and displays an estimated occupancy rate with a visual scale and an explanation of the result.

## ✨ Dashboard features

- Modern, responsive Streamlit interface with a focused hospital-analytics layout.
- Clearly separated hospital capacity, population, and location input sections.
- Interactive ICU occupancy input and input validation.
- Prediction panel showing the estimated occupancy percentage and a bounded visual scale.
- Context metrics for staffed bed capacity, ICU occupancy input, and training-record count.
- Expandable submitted-scenario and model-methodology details.
- Friendly error messages with expandable technical details.
- Prominent educational-use and responsible-interpretation warnings.

## 🧠 Machine-learning workflow

The application trains and caches a scikit-learn pipeline from the included Dataset.csv file.

```text
Dataset.csv
    |
    v
Select model features and target
    |
    v
Convert numeric columns and remove rows
with missing target values
    |
    v
Preprocessing
    |-- Numeric: median imputation -> standard scaling
    |-- Categorical: most-frequent imputation -> one-hot encoding
    |
    v
Gradient Boosting Regressor
    |
    v
Streamlit scenario form
    |
    v
Predicted All Bed Occupancy Rate
```

### Model details

| Component | Implementation |
|---|---|
| Learning task | Regression |
| Estimator | GradientBoostingRegressor |
| Random state | 42 |
| Numeric missing values | Median imputation |
| Numeric scaling | StandardScaler |
| Categorical missing values | Most-frequent imputation |
| Categorical encoding | OneHotEncoder(handle_unknown="ignore") |
| Target column | All Bed Occupancy Rate |

**Evaluation note:** No accuracy, MAE, RMSE, or R² score is claimed here. Model performance should be reported only after a reproducible held-out test or cross-validation evaluation.

## 📊 Input features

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

**Prediction target:** All Bed Occupancy Rate — the overall hospital bed occupancy rate estimated by the regression model.

## 🛠️ Technology stack

- **Language:** Python
- **Web application:** Streamlit
- **Data processing:** Pandas, NumPy
- **Machine learning:** scikit-learn
- **Model persistence (optional local training):** Joblib
- **Numerical computing:** SciPy

## 🚀 Run locally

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

### 4. Start the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## ☁️ Deployment

The project can be deployed using [Streamlit Community Cloud](https://share.streamlit.io/).

1. Sign in to Streamlit Community Cloud and connect GitHub.
2. Select this repository and the main branch.
3. Set the main file path to app.py.
4. Use a Python runtime compatible with the pinned packages in requirements.txt.
5. Deploy the application.

**Deployment note:** Keep Dataset.csv in the repository root. The Streamlit app trains its model from this dataset when the app starts; it does not load the optional model.pkl file. The first model preparation can take longer than subsequent reruns because the fitted pipeline is cached while the Streamlit process remains active.

## 📁 Repository structure

```text
Predicting-Hospital-Bed-Occupancy-Rate/
|
|-- app.py                 # Streamlit dashboard and cached model training
|-- Dataset.csv            # Dataset used to train the prediction model
|-- train_model.py         # Optional script to train and save model.pkl
|-- model_pipeline.py      # Backward-compatible training entry point
|-- ML_Project.ipynb       # Exploratory machine-learning notebook
|-- model.pkl              # Optional serialized model artifact
|-- requirements.txt       # Python package dependencies
|-- runtime.txt            # Hosting runtime hint
|-- .streamlit/config.toml # Streamlit server configuration
|-- README.md              # Project documentation
```

## 🧪 Optional: train and save a model file

The Streamlit application trains from Dataset.csv automatically. To generate a local serialized model file as well, run:

```bash
python train_model.py
```

This creates model.pkl in the project directory. The current Streamlit app does not load this file; it builds and caches its own pipeline from the dataset.

## 🔍 Validation and responsible use

Before considering this model for anything beyond a learning demonstration:

- Evaluate it with a held-out test set or cross-validation.
- Report regression metrics such as MAE, RMSE, and R².
- Check for data leakage, duplicate records, and time-related leakage.
- Test generalization across hospitals, counties, and time periods.
- Review dataset provenance, freshness, representativeness, and missing-data patterns.
- Have prediction errors reviewed by qualified healthcare and data-science professionals.

The displayed estimate is a model output, not live hospital status, an operational alert, or a guarantee of future occupancy. The 70% and 85% messages in the interface are display thresholds only, not validated clinical or operational thresholds.

## 🔮 Possible future improvements

- Add reproducible model evaluation and a metrics report.
- Add exploratory data analysis and feature-importance visualizations.
- Compare Gradient Boosting with other regression algorithms.
- Add automated data-quality checks and dataset documentation.
- Add monitoring for data drift and model performance.
- Expand automated tests for preprocessing, input validation, and prediction behavior.

## 👨‍💻 Author

**Naveen Sindhu**

- GitHub: [@Naveen022004](https://github.com/Naveen022004)
- Repository: [Predicting-Hospital-Bed-Occupancy-Rate](https://github.com/Naveen022004/Predicting-Hospital-Bed-Occupancy-Rate)

## 📄 License

No license information is specified in this repository. Check for a LICENSE file before reusing, modifying, or distributing the project.
