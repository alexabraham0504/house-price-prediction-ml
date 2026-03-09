"""
House Price Prediction - Flask API
====================================
A RESTful API that serves house price predictions using 
the trained Linear Regression model.

Endpoints:
    GET  /            → Welcome message and API info
    POST /predict     → Predict house price from input features
    GET  /health      → Health check endpoint
"""

import os
import sys
import numpy as np
from flask import Flask, request, jsonify, render_template
import joblib


# ──────────────────────────────────────────────
# App Configuration
# ──────────────────────────────────────────────
TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
app = Flask(__name__, template_folder=TEMPLATE_DIR)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "house_price_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "model", "scaler.pkl")


# ──────────────────────────────────────────────
# Load Model and Scaler
# ──────────────────────────────────────────────
def load_model():
    """Load the trained model and scaler from disk."""
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file not found at '{MODEL_PATH}'")
        print("   Please run 'python model/train_model.py' first.")
        sys.exit(1)
    if not os.path.exists(SCALER_PATH):
        print(f"❌ Scaler file not found at '{SCALER_PATH}'")
        print("   Please run 'python model/train_model.py' first.")
        sys.exit(1)

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("✅ Model and scaler loaded successfully!")
    return model, scaler


model, scaler = load_model()


# ──────────────────────────────────────────────
# API Routes
# ──────────────────────────────────────────────

@app.route("/", methods=["GET"])
def home():
    """Serve the frontend UI."""
    return render_template("index.html")


@app.route("/api", methods=["GET"])
def api_info():
    """API information endpoint."""
    return jsonify({
        "message": "House Price Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "POST /predict": "Predict house price",
            "GET /health": "API health check"
        },
        "example_request": {
            "url": "POST /predict",
            "body": {
                "rooms": 4,
                "area": 2000,
                "location_factor": 8
            }
        }
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict house price based on input features.
    
    Expected JSON body:
    {
        "rooms": <int>,
        "area": <float>,
        "location_factor": <float>
    }
    
    Returns:
    {
        "predicted_price": <float>,
        "input_features": { ... },
        "status": "success"
    }
    """
    try:
        # Get JSON data from request
        data = request.get_json()

        # Validate that JSON data was provided
        if data is None:
            return jsonify({
                "status": "error",
                "message": "No JSON data provided. Please send a JSON body with 'rooms', 'area', and 'location_factor'."
            }), 400

        # Validate required fields
        required_fields = ["rooms", "area", "location_factor"]
        missing_fields = [field for field in required_fields if field not in data]

        if missing_fields:
            return jsonify({
                "status": "error",
                "message": f"Missing required fields: {', '.join(missing_fields)}",
                "required_fields": required_fields,
                "example": {
                    "rooms": 4,
                    "area": 2000,
                    "location_factor": 8
                }
            }), 400

        # Extract and validate feature values
        try:
            rooms = float(data["rooms"])
            area = float(data["area"])
            location_factor = float(data["location_factor"])
        except (ValueError, TypeError):
            return jsonify({
                "status": "error",
                "message": "All input values must be numeric."
            }), 400

        # Validate value ranges
        if rooms <= 0 or area <= 0 or location_factor <= 0:
            return jsonify({
                "status": "error",
                "message": "All values must be positive numbers."
            }), 400

        # Prepare features and make prediction
        features = np.array([[rooms, area, location_factor]])
        features_scaled = scaler.transform(features)
        predicted_price = model.predict(features_scaled)[0]

        # Round to 2 decimal places
        predicted_price = round(float(predicted_price), 2)

        return jsonify({
            "status": "success",
            "predicted_price": predicted_price,
            "formatted_price": f"₹{predicted_price:,.2f}",
            "input_features": {
                "rooms": rooms,
                "area": area,
                "location_factor": location_factor
            },
            "model": "Linear Regression"
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"An unexpected error occurred: {str(e)}"
        }), 500


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint to verify API is running."""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "message": "API is running and ready for predictions!"
    })


# ──────────────────────────────────────────────
# Run the Application
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  🏠 House Price Prediction API")
    print("  Starting server on http://127.0.0.1:5000")
    print("=" * 50)
    print("\nAvailable endpoints:")
    print("   GET  /          -> Frontend UI")
    print("   GET  /api       -> API info")
    print("   POST /predict   -> Make a prediction")
    print("   GET  /health    -> Health check")
    print("\n" + "─" * 50)

    app.run(debug=True, host="127.0.0.1", port=5000)
