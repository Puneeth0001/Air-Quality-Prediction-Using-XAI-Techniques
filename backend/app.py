from flask import Flask, request, jsonify
import pickle
import numpy as np
from flask_cors import CORS
from sklearn.neighbors import NearestNeighbors
from lime.lime_tabular import LimeTabularExplainer
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Load dataset
df = pd.read_csv("city_day.csv")

feature_names = ["PM2.5", "PM10", "CO", "NO2"]
df = df[feature_names + ["AQI"]].dropna()

X_train = df[feature_names].values

# KNN
knn = NearestNeighbors(n_neighbors=3)
knn.fit(X_train)

# LIME
explainer = LimeTabularExplainer(
    training_data=X_train,
    feature_names=feature_names,
    mode="regression"
)

@app.route("/")
def home():
    return "AQI Backend Running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    # Validation
    try:
        input_features = np.array([
            float(data["PM2.5"]),
            float(data["PM10"]),
            float(data["CO"]),
            float(data["NO2"])
        ])
    except:
        return jsonify({"error": "Invalid input"}), 400

    # Prediction
    prediction = model.predict([input_features])[0]

    # Category
    if prediction <= 50:
        category = "Good"
    elif prediction <= 100:
        category = "Moderate"
    elif prediction <= 200:
        category = "Poor"
    else:
        category = "Very Poor"

    # Feature Importance
    importances = model.feature_importances_

    # KNN
    distances, indices = knn.kneighbors([input_features])

    # LIME
    lime_exp = explainer.explain_instance(
        input_features,
        model.predict,
        num_features=4
    )

    # -------- COMPARISON --------
    shap_top = ["PM2.5", "PM2.5_lag1", "CO"]   # from your analysis
    lime_top = lime_exp.as_list()[0][0]
    max_importance = float(max(importances))
    knn_dist = float(distances[0][0])
    gan_samples = 2000

    return jsonify({
        "aqi": float(prediction),
        "category": category,

        "feature_importance": importances.tolist(),
        "lime_explanation": lime_exp.as_list(),

        "comparison": {
            "SHAP": shap_top,
            "LIME": lime_top,
            "FeatureImportance": max_importance,
            "KNN": knn_dist,
            "GAN": gan_samples
        }
    })

if __name__ == "__main__":
    app.run(debug=True)