import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
import xgboost as xgb

# -----------------------------
# STEP 1: Load dataset
# -----------------------------
df = pd.read_csv("city_day.csv")

# Select important features
features = ["PM2.5", "PM10", "CO", "NO2"]
df = df[features + ["AQI"]].dropna()

# Define X and y
X = df[features].values
y = df["AQI"].values

# -----------------------------
# STEP 2: Generate Synthetic Data (GAN-like)
# -----------------------------
def generate_synthetic_data(X, y, n_samples=2000):
    noise = np.random.normal(0, 0.05, X.shape)
    X_fake = X + noise
    y_fake = y + np.random.normal(0, 5, len(y))
    return X_fake[:n_samples], y_fake[:n_samples]

X_fake, y_fake = generate_synthetic_data(X, y)

# Combine real + synthetic data
X = np.vstack([X, X_fake])
y = np.concatenate([y, y_fake])

# -----------------------------
# STEP 3: Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# STEP 4: Train model
# -----------------------------
model = xgb.XGBRegressor(n_estimators=200)
model.fit(X_train, y_train)

# -----------------------------
# STEP 5: Save model
# -----------------------------
pickle.dump(model, open("model.pkl", "wb"))

print("✅ Model trained with synthetic data & saved as model.pkl")