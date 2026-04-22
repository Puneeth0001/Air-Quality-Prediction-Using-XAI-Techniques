import React from "react";

function Result({ data }) {

  const getColor = (category) => {
    if (category === "Good") return "#2ecc71";
    if (category === "Moderate") return "#f1c40f";
    if (category === "Poor") return "#e67e22";
    return "#e74c3c";
  };

  const labels = ["PM2.5", "PM10", "CO", "NO2"];

  const getImpact = (val) => {
    if (val > 0.3) return "High";
    if (val > 0.1) return "Medium";
    return "Low";
  };

  return (
    <div>

      <h2 style={{ color: getColor(data.category) }}>
        AQI: {data.aqi.toFixed(2)}
      </h2>

      <h3>Status: {data.category}</h3>

      <h4>Explanation:</h4>
      <p>
        Air quality is {data.category} mainly due to high PM2.5 and PM10 levels.
      </p>

      <h4>Main Causes:</h4>
      <ul>
        {data.feature_importance.map((val, i) => (
          <li key={i}>
            {labels[i]} → {getImpact(val)}
          </li>
        ))}
      </ul>

      <h4>LIME Explanation:</h4>
      <ul>
        {data.lime_explanation.map((item, i) => (
          <li key={i}>
            {item[0]} → {item[1].toFixed(2)}
          </li>
        ))}
      </ul>

      <h4>SHAP</h4>
      <img src="/07_shap_global_bar.png" width="450" alt="shap" />

      {/* 🔥 COMPARISON */}
      <h3>Technique Comparison (Live)</h3>

      <table border="1" style={{ margin: "auto" }}>
        <thead>
          <tr>
            <th>Technique</th>
            <th>Output</th>
            <th>Result</th>
            <th>Meaning</th>
          </tr>
        </thead>
        <tbody>

          <tr>
            <td>SHAP</td>
            <td>Top Features</td>
            <td>{data.comparison.SHAP.join(", ")}</td>
            <td>Most influential pollutants</td>
          </tr>

          <tr>
            <td>LIME</td>
            <td>Local Explanation</td>
            <td>{data.comparison.LIME}</td>
            <td>Key feature for this prediction</td>
          </tr>

          <tr>
            <td>Feature Importance</td>
            <td>Score</td>
            <td>{data.comparison.FeatureImportance.toFixed(2)}</td>
            <td>Global importance</td>
          </tr>

          <tr>
            <td>KNN</td>
            <td>Distance</td>
            <td>{data.comparison.KNN.toFixed(2)}</td>
            <td>Similarity to past data</td>
          </tr>

          <tr>
            <td>GAN</td>
            <td>Samples</td>
            <td>{data.comparison.GAN}</td>
            <td>Improves dataset</td>
          </tr>

        </tbody>
      </table>

    </div>
  );
}

export default Result;