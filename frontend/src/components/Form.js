import React, { useState } from "react";

function Form({ setResult }) {
  const [formData, setFormData] = useState({
    "PM2.5": "",
    PM10: "",
    CO: "",
    NO2: ""
  });

  const handleChange = (e) => {
    setFormData({
      ...formData,
      [e.target.name]: e.target.value
    });
  };

  const handleSubmit = async (e) => {
    e.preventDefault();

    for (let key in formData) {
      if (formData[key] === "" || isNaN(formData[key])) {
        alert("Please enter valid values");
        return;
      }
    }

    const response = await fetch("http://127.0.0.1:5000/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify(formData)
    });

    const data = await response.json();

    if (data.error) {
      alert(data.error);
      return;
    }

    setResult(data);
  };

  const handleReset = () => {
    setFormData({
      "PM2.5": "",
      PM10: "",
      CO: "",
      NO2: ""
    });
    setResult(null);
  };

  const fillSample = () => {
    setFormData({
      "PM2.5": 120,
      PM10: 180,
      CO: 1.2,
      NO2: 40
    });
  };

  return (
    <form onSubmit={handleSubmit} className="form">

      <div>
        <label>PM2.5 (µg/m³)</label>
        <input name="PM2.5" value={formData["PM2.5"]} onChange={handleChange} />
      </div>

      <div>
        <label>PM10</label>
        <input name="PM10" value={formData.PM10} onChange={handleChange} />
      </div>

      <div>
        <label>CO (mg/m³)</label>
        <input name="CO" value={formData.CO} onChange={handleChange} />
      </div>

      <div>
        <label>NO2</label>
        <input name="NO2" value={formData.NO2} onChange={handleChange} />
      </div>

      <div className="buttons">
        <button type="submit">Predict</button>
        <button type="button" onClick={fillSample}>Sample</button>
        <button type="button" onClick={handleReset}>Reset</button>
      </div>

    </form>
  );
}

export default Form;