import os
from pathlib import Path

import joblib
import pandas as pd

from flask import Flask, request, jsonify


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = Path(os.environ.get(
    "MODEL_PATH", PROJECT_ROOT / "models" / "flight_price_model.pkl"
))

PREPROCESSOR_PATH = Path(os.environ.get(
    "PREPROCESSOR_PATH",
    PROJECT_ROOT / "data" / "preprocessor.pkl"
))


# --------------------------------------------------
# 2. Load trained model and preprocessor
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not PREPROCESSOR_PATH.exists():
    raise FileNotFoundError(
        f"Preprocessor not found: {PREPROCESSOR_PATH}"
    )

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)


# --------------------------------------------------
# 3. Initialize Flask
# --------------------------------------------------

app = Flask(__name__)


# --------------------------------------------------
# 4. Health check endpoint
# --------------------------------------------------

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "message": "Flight Price Prediction API is running!",
        "status": "success"
    })


@app.route("/health", methods=["GET"])
def health():

    return jsonify({"status": "healthy"}), 200


# --------------------------------------------------
# 5. Flight price prediction endpoint
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "error": "Please provide valid JSON input."
            }), 400

        required_fields = [
            "from",
            "to",
            "flightType",
            "time",
            "distance",
            "agency",
            "date"
        ]

        missing_fields = [
            field for field in required_fields
            if field not in data
        ]

        if missing_fields:
            return jsonify({
                "error": "Missing required fields",
                "missing_fields": missing_fields
            }), 400

        # Convert travel date into model features
        travel_date = pd.to_datetime(
            data["date"],
            format="%Y-%m-%d",
            errors="raise"
        )

        # Prepare input data
        input_data = pd.DataFrame([{
            "from": data["from"],
            "to": data["to"],
            "flightType": data["flightType"],
            "time": float(data["time"]),
            "distance": float(data["distance"]),
            "agency": data["agency"],
            "year": travel_date.year,
            "month": travel_date.month,
            "day": travel_date.day
        }])

        # Apply saved preprocessing
        processed_data = preprocessor.transform(input_data)

        # Predict flight price
        prediction = model.predict(processed_data)

        predicted_price = float(prediction[0])

        return jsonify({
            "status": "success",
            "predicted_price": round(predicted_price, 2),
            "currency": "dataset price units"
        })

    except (ValueError, TypeError):
        return jsonify({
            "error": "Invalid input. Check the date and numeric values."
        }), 400

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


# --------------------------------------------------
# 6. Run Flask application
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", 5001)),
        debug=False
    )