# Explainable Air Quality Prediction
## XGBoost + SHAP | India Air Quality Dataset (2015–2020)

---

## Quick Start

### Step 1 — Download Dataset
Go to Kaggle and download the dataset:
**https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india**

Download `city_day.csv` and place it in the same folder as `air_quality_xai_project.py`.

### Step 2 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Run the Project
```bash
python air_quality_xai_project.py
```

All plots and results save to the `outputs/` folder automatically.

---

## Dataset Info

| Property | Detail |
|---|---|
| Source | Central Pollution Control Board (CPCB), India |
| Kaggle link | rohanrao/air-quality-data-in-india |
| Period | 2015 – 2020 |
| Cities | 26 major Indian cities |
| Key file | city_day.csv |
| Features | PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene, Xylene, AQI |

---

## Target Variable: AQI

**Why AQI (not PM2.5)?**
- AQI is the composite index used by CPCB — most policy-relevant
- Combines all sub-indices (PM2.5, PM10, NO2, SO2, CO, O3)
- Widely cited in public health literature
- Best for SHAP pollution source attribution (all pollutants contribute)

AQI Buckets (Indian standard):
- 0–50: Good
- 51–100: Satisfactory
- 101–200: Moderate
- 201–300: Poor
- 301–400: Very Poor
- 401+: Severe

---

## Project Pipeline

```
Data (city_day.csv)
    │
    ▼
EDA & Visualization
    │
    ▼
Feature Engineering
(Temporal + Lag + Rolling)
    │
    ▼
Preprocessing
(Median imputation, train/test split)
    │
    ▼
XGBoost Training ──── Baselines (LR, DT, RF, GBM)
    │
    ▼
Evaluation (RMSE, MAE, R², MAPE, 5-fold CV)
    │
    ▼
SHAP Global (Bar + Beeswarm)
    │
    ▼
SHAP Local (Waterfall per sample)
    │
    ▼
SHAP Dependence Plots
    │
    ▼
Temporal/Seasonal Analysis
    │
    ▼
City-Level Source Attribution
    │
    ▼
outputs/ (13 plots + CSV)
```

---

## Output Files

| File | Description |
|---|---|
| 01_eda_aqi_distribution.png | AQI histogram + city rankings |
| 02_eda_aqi_trend.png | National AQI time series 2015–2020 |
| 03_eda_correlation.png | Pollutant correlation heatmap |
| 04_model_comparison.png | XGBoost vs baselines (R², RMSE, MAE) |
| 05_actual_vs_predicted.png | Scatter: actual vs predicted AQI |
| 06_residuals.png | Residual analysis |
| 07_shap_global_bar.png | Global SHAP feature importance |
| 08_shap_beeswarm.png | SHAP beeswarm summary plot |
| 09_shap_local_*.png | Local explanations (3 samples) |
| 10_shap_dependence.png | SHAP dependence for top 4 features |
| 11_seasonal_shap.png | Seasonal pollution source attribution |
| 12_monthly_aqi.png | Monthly AQI pattern |
| 13_city_attribution.png | Per-city SHAP source breakdown |
| model_comparison.csv | All model metrics table |

---

## Conference Paper Mapping

| Paper Section | Code Step | Output |
|---|---|---|
| 3.1 Dataset | Steps 1–2 | — |
| 3.2 Preprocessing | Steps 3–4 | — |
| 3.3 Model | Step 5 | — |
| 4.1 Performance | Step 6–7 | plots 04, 05, 06 |
| 4.2 Global XAI | Step 8 | plots 07, 08 |
| 4.3 Local XAI | Step 9 | plot 09 |
| 4.4 Source Analysis | Steps 10–12 | plots 10–13 |

---

## Optional: Hyperparameter Tuning with Optuna

Add this block before model training for auto-tuning:

```python
import optuna

def objective(trial):
    params = {
        "n_estimators"     : trial.suggest_int("n_estimators", 200, 800),
        "learning_rate"    : trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth"        : trial.suggest_int("max_depth", 3, 10),
        "subsample"        : trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree" : trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight" : trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha"        : trial.suggest_float("reg_alpha", 0.0, 1.0),
        "reg_lambda"       : trial.suggest_float("reg_lambda", 0.5, 2.0),
        "random_state"     : 42,
        "n_jobs"           : -1,
    }
    model = xgb.XGBRegressor(**params)
    score = cross_val_score(model, X_train, y_train, cv=3, scoring="r2").mean()
    return score

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50, show_progress_bar=True)
print("Best params:", study.best_params)
```
