import React, { useState } from "react";
import Form from "./components/Form";
import Result from "./components/Result";
import "./App.css";

function App() {
  const [result, setResult] = useState(null);

  return (
    <div className="app">
      <h1>🌍 Air Quality Prediction System</h1>

      <div className="card">
        <Form setResult={setResult} />
      </div>

      {result && (
        <div className="card">
          <Result data={result} />
        </div>
      )}
    </div>
  );
}

export default App;