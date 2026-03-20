from flask import Flask, request, jsonify, render_template_string
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# =========================
# 🔹 Load Model Files
# =========================
model = joblib.load("health_model.pkl")
features = joblib.load("feature_names.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# =========================
# 🔹 Convert Input
# =========================
def convert_input(symptoms_list):
    input_data = dict.fromkeys(features, 0)

    for s in symptoms_list:
        s = s.strip().lower()
        if s in input_data:
            input_data[s] = 1

    return pd.DataFrame([input_data])

# =========================
# 🔥 UI (HTML inside Python)
# =========================
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>AI Health Predictor</title>
    <style>
        body {
            font-family: Arial;
            background: linear-gradient(to right, #0f2027, #203a43, #2c5364);
            color: white;
            text-align: center;
            padding: 40px;
        }

        h1 {
            margin-bottom: 20px;
        }

        select {
            width: 60%;
            height: 200px;
            padding: 10px;
            border-radius: 10px;
        }

        button {
            margin-top: 20px;
            padding: 12px 25px;
            border: none;
            border-radius: 8px;
            background: orange;
            color: black;
            font-size: 16px;
            cursor: pointer;
        }

        #result {
            margin-top: 30px;
            background: rgba(255,255,255,0.1);
            padding: 20px;
            border-radius: 10px;
        }
    </style>
</head>
<body>

<h1>🩺 AI Disease Prediction System</h1>

<p>Select Symptoms:</p>

<select id="symptoms" multiple>
{% for s in symptoms %}
<option value="{{s}}">{{s}}</option>
{% endfor %}
</select>

<br>
<button onclick="predict()">Predict</button>

<div id="result"></div>

<script>
async function predict() {
    let selected = document.getElementById("symptoms");
    let values = Array.from(selected.selectedOptions).map(o => o.value);

    let response = await fetch("/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({ symptoms: values })
    });

    let data = await response.json();

    let resultHTML = "<h3>Top Predictions:</h3>";

    if(data.error){
        resultHTML = "<p style='color:red'>" + data.error + "</p>";
    } else {
        data.predictions.forEach(p => {
            resultHTML += `<p><b>${p.disease}</b> (${p.confidence}%)</p>`;
        });

        resultHTML += `<br><b>Risk Level:</b> ${data.risk}`;
    }

    document.getElementById("result").innerHTML = resultHTML;
}
</script>

</body>
</html>
"""

# =========================
# 🔹 Routes
# =========================
@app.route("/")
def home():
    return render_template_string(HTML_PAGE, symptoms=features)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        symptoms = data.get("symptoms", [])

        if not symptoms:
            return jsonify({"error": "No symptoms selected"}), 400

        input_df = convert_input(symptoms)

        probs = model.predict_proba(input_df)[0]

        top3_idx = np.argsort(probs)[-3:][::-1]

        diseases = label_encoder.inverse_transform(top3_idx)
        confidences = probs[top3_idx]

        predictions = []
        for i in range(3):
            predictions.append({
                "disease": diseases[i],
                "confidence": round(float(confidences[i]) * 100, 2)
            })

        # Risk Logic
        high_risk = ["chest pain", "shortness of breath"]
        medium_risk = ["fever", "vomiting"]

        if any(s in symptoms for s in high_risk):
            risk = "HIGH"
        elif any(s in symptoms for s in medium_risk):
            risk = "MEDIUM"
        else:
            risk = "LOW"

        return jsonify({
            "predictions": predictions,
            "risk": risk
        })

    except Exception as e:
        return jsonify({"error": str(e)})

# =========================
# 🔹 Run
# =========================
if __name__ == "__main__":
    app.run(debug=True)