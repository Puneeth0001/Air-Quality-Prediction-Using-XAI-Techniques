"""
================================================================
EXPLAINABLE AIR QUALITY PREDICTION & POLLUTION SOURCE ANALYSIS
XGBoost + SHAP | India Air Quality Dataset (2015-2020)
================================================================
Dataset : Kaggle - Air Quality Data in India (rohanrao)
          https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india
Target  : AQI (regression)
================================================================"""

# ================================================================
# 1. IMPORTS
# ================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                             r2_score, mean_absolute_percentage_error)
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

import xgboost as xgb
import shap

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 130, "font.size": 11})

# ================================================================
# 2. CONFIGURATION
# ================================================================
DATA_PATH    = "city_day.csv"
OUTPUT_DIR   = "outputs"
RANDOM_STATE = 42
TEST_SIZE    = 0.2
TARGET       = "AQI"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================================================================
# 3. DATA LOADING
# ================================================================
print("=" * 60)
print("STEP 1: Loading Data")
print("=" * 60)

df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
print(f"  Shape     : {df.shape}")
print(f"  Columns   : {list(df.columns)}")
print(f"  Date range: {df['Date'].min()} → {df['Date'].max()}")
print(f"  Cities    : {df['City'].nunique()} unique cities")
print(f"\n  Missing values:\n{df.isnull().sum()}")

# ================================================================
# 4. EXPLORATORY DATA ANALYSIS
# ================================================================
print("\n" + "=" * 60)
print("STEP 2: Exploratory Data Analysis")
print("=" * 60)

POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx",
              "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]

# --- 4.1 AQI Distribution + City Rankings ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(df[TARGET].dropna(), bins=60, color="#2e86de", edgecolor="white", linewidth=0.5)
axes[0].set_title("AQI Distribution (All Cities, 2015–2020)")
axes[0].set_xlabel("AQI")
axes[0].set_ylabel("Frequency")
axes[0].axvline(df[TARGET].mean(), color="red", lw=1.5, linestyle="--",
                label=f"Mean={df[TARGET].mean():.1f}")
axes[0].legend()

city_aqi = df.groupby("City")[TARGET].median().sort_values(ascending=False).head(15)
bar_colors = ["#e74c3c" if v > 200 else "#f39c12" if v > 100 else "#27ae60"
              for v in city_aqi.values]
axes[1].barh(city_aqi.index[::-1], city_aqi.values[::-1],
             color=bar_colors[::-1], edgecolor="white")
axes[1].set_title("Median AQI by City (Top 15)")
axes[1].set_xlabel("Median AQI")
axes[1].axvline(100, color="grey", lw=1, linestyle="--", label="AQI=100 (Moderate)")
axes[1].legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/01_eda_aqi_distribution.png", bbox_inches="tight")
plt.show()
print("  Saved: 01_eda_aqi_distribution.png")

# --- 4.2 AQI Trend Over Time ---
df_time = df.groupby("Date")[TARGET].mean().reset_index()
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(df_time["Date"], df_time[TARGET], color="#2e86de", lw=1, alpha=0.7)
rolling = df_time.set_index("Date")[TARGET].rolling("30D").mean()
ax.plot(rolling.index, rolling.values, color="#e74c3c", lw=2, label="30-day rolling mean")
ax.set_title("National Average AQI Over Time (2015–2020)")
ax.set_ylabel("Average AQI")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/02_eda_aqi_trend.png", bbox_inches="tight")
plt.show()
print("  Saved: 02_eda_aqi_trend.png")

# --- 4.3 Correlation Heatmap ---
corr_cols = POLLUTANTS + [TARGET]
corr_data = df[corr_cols].dropna()
fig, ax = plt.subplots(figsize=(11, 9))
mask = np.triu(np.ones_like(corr_data.corr(), dtype=bool))
sns.heatmap(corr_data.corr(), mask=mask, annot=True, fmt=".2f",
            cmap="coolwarm", vmin=-1, vmax=1, center=0,
            ax=ax, linewidths=0.5, annot_kws={"size": 8})
ax.set_title("Pollutant Correlation Matrix")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/03_eda_correlation.png", bbox_inches="tight")
plt.show()
print("  Saved: 03_eda_correlation.png")

# ================================================================
# 5. FEATURE ENGINEERING
# ================================================================
print("\n" + "=" * 60)
print("STEP 3: Feature Engineering")
print("=" * 60)

df = df.sort_values(["City", "Date"]).reset_index(drop=True)

# Temporal features
df["Year"]      = df["Date"].dt.year
df["Month"]     = df["Date"].dt.month
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["Quarter"]   = df["Date"].dt.quarter
df["DayOfYear"] = df["Date"].dt.dayofyear
df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)

# FIX: use apply instead of map for Season (pandas 3.0 compatibility)
season_lookup = {12:0, 1:0, 2:0, 3:1, 4:1, 5:1, 6:2, 7:2, 8:2, 9:3, 10:3, 11:3}
df["Season"] = df["Month"].apply(lambda m: season_lookup.get(int(m), 0))

# Lag and rolling features per city
for col in ["PM2.5", "PM10", "NO2"]:
    df[f"{col}_lag1"]  = df.groupby("City")[col].shift(1)
    df[f"{col}_lag7"]  = df.groupby("City")[col].shift(7)
    df[f"{col}_roll7"] = df.groupby("City")[col].transform(
                            lambda x: x.rolling(7, min_periods=1).mean())

# City label encoding
df["City_enc"] = df["City"].astype("category").cat.codes

print(f"  Features after engineering: {df.shape[1]} columns")

# ================================================================
# 6. PREPROCESSING
# ================================================================
print("\n" + "=" * 60)
print("STEP 4: Preprocessing")
print("=" * 60)

FEATURE_COLS = [
    "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2",
    "O3", "Benzene", "Toluene", "Xylene",
    "Year", "Month", "DayOfWeek", "Quarter", "DayOfYear",
    "IsWeekend", "Season", "City_enc",
    "PM2.5_lag1", "PM2.5_lag7", "PM2.5_roll7",
    "PM10_lag1",  "PM10_lag7",  "PM10_roll7",
    "NO2_lag1",   "NO2_lag7",   "NO2_roll7",
]

df_model = df[FEATURE_COLS + [TARGET]].dropna(subset=[TARGET]).copy()
df_model[FEATURE_COLS] = df_model[FEATURE_COLS].fillna(df_model[FEATURE_COLS].median())

print(f"  Final dataset shape : {df_model.shape}")
print(f"  Target (AQI) stats  : mean={df_model[TARGET].mean():.1f},"
      f" std={df_model[TARGET].std():.1f},"
      f" min={df_model[TARGET].min():.1f},"
      f" max={df_model[TARGET].max():.1f}")

X = df_model[FEATURE_COLS]
y = df_model[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

print(f"  Train : {X_train.shape[0]} samples")
print(f"  Test  : {X_test.shape[0]} samples")

# ================================================================
# 7. MODEL TRAINING
# ================================================================
print("\n" + "=" * 60)
print("STEP 5: Model Training")
print("=" * 60)

xgb_params = {
    "n_estimators"        : 500,
    "learning_rate"       : 0.05,
    "max_depth"           : 7,
    "subsample"           : 0.8,
    "colsample_bytree"    : 0.8,
    "min_child_weight"    : 3,
    "reg_alpha"           : 0.1,
    "reg_lambda"          : 1.0,
    "random_state"        : RANDOM_STATE,
    "n_jobs"              : -1,
    "early_stopping_rounds": 20,
    "eval_metric"         : "rmse",
}

xgb_model = xgb.XGBRegressor(**xgb_params)
xgb_model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              verbose=False)
print("  XGBoost training complete.")

baselines = {
    "Linear Regression" : LinearRegression(),
    "Decision Tree"     : DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE),
    "Random Forest"     : RandomForestRegressor(n_estimators=200, n_jobs=-1,
                                                 random_state=RANDOM_STATE),
    "Gradient Boosting" : GradientBoostingRegressor(n_estimators=200,
                                                     random_state=RANDOM_STATE),
}

# ================================================================
# 8. EVALUATION
# ================================================================
print("\n" + "=" * 60)
print("STEP 6: Model Evaluation")
print("=" * 60)

def evaluate(model, X_tr, y_tr, X_te, y_te, name="Model"):
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    rmse = np.sqrt(mean_squared_error(y_te, pred))
    mae  = mean_absolute_error(y_te, pred)
    r2   = r2_score(y_te, pred)
    mape = mean_absolute_percentage_error(y_te, pred) * 100
    print(f"  {name:<22} RMSE={rmse:6.2f}  MAE={mae:6.2f}  R²={r2:.4f}  MAPE={mape:.2f}%")
    return {"Model": name, "RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape}

results = []

xgb_pred = xgb_model.predict(X_test)
xgb_res  = {
    "Model": "XGBoost (ours)",
    "RMSE" : np.sqrt(mean_squared_error(y_test, xgb_pred)),
    "MAE"  : mean_absolute_error(y_test, xgb_pred),
    "R2"   : r2_score(y_test, xgb_pred),
    "MAPE" : mean_absolute_percentage_error(y_test, xgb_pred) * 100,
}
print(f"  {'XGBoost (ours)':<22} RMSE={xgb_res['RMSE']:6.2f}  MAE={xgb_res['MAE']:6.2f}"
      f"  R²={xgb_res['R2']:.4f}  MAPE={xgb_res['MAPE']:.2f}%")
results.append(xgb_res)

for name, model in baselines.items():
    results.append(evaluate(model, X_train, y_train, X_test, y_test, name))

results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
results_df.to_csv(f"{OUTPUT_DIR}/model_comparison.csv", index=False)

# Model comparison chart
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
metrics = [("R2",   "R² Score (↑ better)",  True),
           ("RMSE", "RMSE (↓ better)",       False),
           ("MAE",  "MAE (↓ better)",        False)]

for ax, (metric, label, higher_better) in zip(axes, metrics):
    data = results_df.sort_values(metric, ascending=not higher_better)
    bar_colors = ["#e74c3c" if m == "XGBoost (ours)" else "#95a5a6" for m in data["Model"]]
    bars = ax.barh(data["Model"], data[metric], color=bar_colors, edgecolor="white")
    ax.set_title(label)
    ax.set_xlabel(metric)
    for bar, val in zip(bars, data[metric]):
        ax.text(bar.get_width() + 0.002 * data[metric].max(),
                bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)

plt.suptitle("Model Performance Comparison — India AQI Prediction", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/04_model_comparison.png", bbox_inches="tight")
plt.show()
print("  Saved: 04_model_comparison.png")

# Actual vs Predicted
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(y_test, xgb_pred, alpha=0.3, s=8, color="#2e86de")
lims = [min(y_test.min(), xgb_pred.min()), max(y_test.max(), xgb_pred.max())]
ax.plot(lims, lims, "r--", lw=1.5, label="Perfect prediction")
ax.set_xlabel("Actual AQI")
ax.set_ylabel("Predicted AQI")
ax.set_title(f"XGBoost — Actual vs Predicted  (R²={xgb_res['R2']:.4f})")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/05_actual_vs_predicted.png", bbox_inches="tight")
plt.show()
print("  Saved: 05_actual_vs_predicted.png")

# Residuals
residuals = y_test - xgb_pred
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(xgb_pred, residuals, alpha=0.3, s=8, color="#8e44ad")
axes[0].axhline(0, color="red", lw=1.5, linestyle="--")
axes[0].set_xlabel("Predicted AQI")
axes[0].set_ylabel("Residual")
axes[0].set_title("Residuals vs Predicted")
axes[1].hist(residuals, bins=60, color="#8e44ad", edgecolor="white")
axes[1].set_xlabel("Residual")
axes[1].set_ylabel("Frequency")
axes[1].set_title("Residual Distribution")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/06_residuals.png", bbox_inches="tight")
plt.show()
print("  Saved: 06_residuals.png")

# ================================================================
# 9. CROSS-VALIDATION
# ================================================================
print("\n" + "=" * 60)
print("STEP 7: 5-Fold Cross-Validation")
print("=" * 60)

cv_params = {k: v for k, v in xgb_params.items()
             if k not in ["early_stopping_rounds", "eval_metric"]}
cv_model  = xgb.XGBRegressor(**cv_params)
kf        = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = cross_val_score(cv_model, X, y, cv=kf, scoring="r2", n_jobs=-1)
print(f"  CV R² scores : {cv_scores.round(4)}")
print(f"  Mean R²      : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ================================================================
# 10. SHAP — GLOBAL
# ================================================================
print("\n" + "=" * 60)
print("STEP 8: SHAP Explainability — Global")
print("=" * 60)

explainer   = shap.TreeExplainer(xgb_model)
sample_size = min(2000, len(X_test))
X_sample    = X_test.sample(sample_size, random_state=RANDOM_STATE)
shap_values = explainer.shap_values(X_sample)

print(f"  SHAP values computed for {sample_size} samples")
print(f"  SHAP matrix shape: {shap_values.shape}")

plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False, color="#e74c3c")
plt.title("Global Feature Importance (Mean |SHAP|)", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/07_shap_global_bar.png", bbox_inches="tight")
plt.show()
print("  Saved: 07_shap_global_bar.png")

plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_sample, show=False)
plt.title("SHAP Summary — Feature Impact Direction & Magnitude", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/08_shap_beeswarm.png", bbox_inches="tight")
plt.show()
print("  Saved: 08_shap_beeswarm.png")

# ================================================================
# 11. SHAP — LOCAL
# ================================================================
print("\n" + "=" * 60)
print("STEP 9: SHAP Explainability — Local")
print("=" * 60)

high_idx = int(np.argmax(xgb_pred))
mid_idx  = int(np.argmin(np.abs(xgb_pred - xgb_pred.mean())))
low_idx  = int(np.argmin(xgb_pred))

for label, idx in [("High Pollution", high_idx),
                   ("Average Day",    mid_idx),
                   ("Low Pollution",  low_idx)]:
    sv = explainer.shap_values(X_test.iloc[[idx]])
    plt.figure(figsize=(12, 4))
    shap.waterfall_plot(
        shap.Explanation(
            values=sv[0],
            base_values=explainer.expected_value,
            data=X_test.iloc[idx],
            feature_names=FEATURE_COLS
        ),
        show=False
    )
    plt.title(f"Local SHAP — {label}  (Predicted AQI: {xgb_pred[idx]:.1f})", fontsize=12)
    plt.tight_layout()
    fname = label.lower().replace(" ", "_")
    plt.savefig(f"{OUTPUT_DIR}/09_shap_local_{fname}.png", bbox_inches="tight")
    plt.show()
    print(f"  Saved: 09_shap_local_{fname}.png")

# ================================================================
# 12. SHAP DEPENDENCE PLOTS
# ================================================================
print("\n" + "=" * 60)
print("STEP 10: SHAP Dependence Plots — Pollution Source Analysis")
print("=" * 60)

mean_shap    = pd.Series(np.abs(shap_values).mean(axis=0),
                         index=FEATURE_COLS).sort_values(ascending=False)
top_features = mean_shap.head(4).index.tolist()
print(f"  Top 4 features: {top_features}")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, feat in zip(axes.flatten(), top_features):
    feat_idx = FEATURE_COLS.index(feat)
    ax.scatter(X_sample[feat], shap_values[:, feat_idx],
               c=shap_values[:, feat_idx], cmap="RdBu_r", alpha=0.4, s=8)
    ax.axhline(0, color="grey", lw=1, linestyle="--")
    ax.set_xlabel(feat)
    ax.set_ylabel("SHAP value")
    ax.set_title(f"SHAP Dependence: {feat}")

plt.suptitle("SHAP Dependence Plots — How Top Features Drive AQI", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/10_shap_dependence.png", bbox_inches="tight")
plt.show()
print("  Saved: 10_shap_dependence.png")

# ================================================================
# 13. SEASONAL / TEMPORAL ANALYSIS
# ================================================================
print("\n" + "=" * 60)
print("STEP 11: Temporal & Seasonal SHAP Analysis")
print("=" * 60)

shap_df = pd.DataFrame(shap_values, columns=FEATURE_COLS, index=X_sample.index)
shap_df["AQI_pred"] = xgb_model.predict(X_sample)

# Extract meta — get Season values BEFORE concat to avoid duplicate column issues
meta = df.loc[X_sample.index, ["City", "Date", "Month", "Season"]].copy()
season_values = meta["Season"].fillna(0).astype(int).values  # plain numpy array

# Drop Season from shap_df if Season is in FEATURE_COLS (causes duplicate after concat)
shap_df_concat = shap_df.copy()
if "Season" in shap_df_concat.columns:
    shap_df_concat = shap_df_concat.drop(columns=["Season"])

shap_meta = pd.concat([meta.reset_index(drop=True),
                        shap_df_concat.reset_index(drop=True)], axis=1)

# Map using plain numpy array — completely avoids pandas map/apply/replace issues
season_name_map = {0: "Winter", 1: "Spring", 2: "Monsoon", 3: "Autumn"}
shap_meta["Season_name"] = [season_name_map.get(int(s), "Unknown") for s in season_values]

top6 = mean_shap.head(6).index.tolist()
seasonal_shap = shap_meta.groupby("Season_name")[top6].mean().abs()

fig, ax = plt.subplots(figsize=(12, 6))
seasonal_shap.T.plot(kind="bar", ax=ax, colormap="Set2", edgecolor="white")
ax.set_title("Seasonal SHAP Contribution — Top Pollutants", fontsize=13)
ax.set_xlabel("Feature")
ax.set_ylabel("Mean |SHAP value|")
ax.legend(title="Season", bbox_to_anchor=(1.02, 1))
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/11_seasonal_shap.png", bbox_inches="tight")
plt.show()
print("  Saved: 11_seasonal_shap.png")

# FIX: convert Date column explicitly before calling .dt accessor
shap_meta["Date"] = pd.to_datetime(shap_meta["Date"])
monthly_aqi = shap_meta.groupby(shap_meta["Date"].dt.month)["AQI_pred"].mean()
month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
vals = monthly_aqi.reindex(range(1, 13)).fillna(0).values
colors = ["#e74c3c" if v > 200 else "#f39c12" if v > 100 else "#27ae60" for v in vals]

fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(month_names, vals, color=colors, edgecolor="white")
ax.set_title("Average Predicted AQI by Month (Seasonal Pattern)", fontsize=13)
ax.set_ylabel("Mean Predicted AQI")
ax.axhline(200, color="red",    lw=1, linestyle="--", label="AQI=200 (Very Poor)")
ax.axhline(100, color="orange", lw=1, linestyle="--", label="AQI=100 (Moderate)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/12_monthly_aqi.png", bbox_inches="tight")
plt.show()
print("  Saved: 12_monthly_aqi.png")

# ================================================================
# 14. CITY-LEVEL SOURCE ATTRIBUTION
# ================================================================
print("\n" + "=" * 60)
print("STEP 12: City-Level Pollution Source Attribution")
print("=" * 60)

city_shap  = shap_meta.groupby("City")[top6].mean().abs()
city_pred  = shap_meta.groupby("City")["AQI_pred"].mean()
top_cities = city_pred.sort_values(ascending=False).head(10).index

fig, ax = plt.subplots(figsize=(14, 7))
city_shap.loc[top_cities].plot(kind="bar", ax=ax, stacked=True,
    colormap="tab10", edgecolor="white", linewidth=0.5)
ax.set_title("SHAP-Based Pollution Source Attribution — Top 10 Most Polluted Cities",
             fontsize=12)
ax.set_xlabel("City")
ax.set_ylabel("Cumulative Mean |SHAP|")
ax.legend(title="Pollutant / Feature", bbox_to_anchor=(1.02, 1))
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/13_city_attribution.png", bbox_inches="tight")
plt.show()
print("  Saved: 13_city_attribution.png")

# ================================================================
# 15. FINAL SUMMARY
# ================================================================
print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

print(f"""
  Dataset      : India Air Quality Data (CPCB via Kaggle, 2015–2020)
  Target       : AQI (regression)
  Train/Test   : {len(X_train)} / {len(X_test)} samples
  Features     : {len(FEATURE_COLS)} (pollutants + temporal + lag)

  ── XGBoost Performance ──
  RMSE  : {xgb_res['RMSE']:.2f}
  MAE   : {xgb_res['MAE']:.2f}
  R²    : {xgb_res['R2']:.4f}
  MAPE  : {xgb_res['MAPE']:.2f}%
  CV R² : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}

  ── Top 5 SHAP Features ──""")

for i, (feat, val) in enumerate(mean_shap.head(5).items(), 1):
    print(f"  {i}. {feat:<20} Mean |SHAP| = {val:.3f}")

print(f"""
  ── All Outputs Saved to {OUTPUT_DIR}/ ──
    01_eda_aqi_distribution.png
    02_eda_aqi_trend.png
    03_eda_correlation.png
    04_model_comparison.png
    05_actual_vs_predicted.png
    06_residuals.png
    07_shap_global_bar.png
    08_shap_beeswarm.png
    09_shap_local_high_pollution.png
    09_shap_local_average_day.png
    09_shap_local_low_pollution.png
    10_shap_dependence.png
    11_seasonal_shap.png
    12_monthly_aqi.png
    13_city_attribution.png
    model_comparison.csv
""")