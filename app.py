from math import isfinite
from pathlib import Path
import os
import pickle

import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, jsonify

# Initialize Flask
app = Flask(__name__)

# Reject oversized request bodies before they are parsed
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

# Accepted input ranges
MAX_TIME_SECONDS = 172800.0
MAX_AMOUNT = 1_000_000_000.0


@app.after_request
def set_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; style-src 'self'; "
        "script-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
    )
    return response


# Load trained model
MODEL_PATH = Path(__file__).parent / "transaction_fraud_detection_model.pkl"

try:
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)
except FileNotFoundError:
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )


def parse_inputs(time_value, amount_value):
    """
    Validate raw transaction inputs and return them as bounded floats.

    Raises ValueError when an input is missing, not numeric, not finite or
    outside the accepted range.
    """

    if isinstance(time_value, bool) or isinstance(amount_value, bool):
        raise ValueError("Inputs must be numeric.")

    time = float(time_value)
    amount = float(amount_value)

    if not isfinite(time) or not isfinite(amount):
        raise ValueError("Inputs must be finite numbers.")

    if not 0.0 <= time <= MAX_TIME_SECONDS:
        raise ValueError("Transaction time is out of range.")

    if not 0.0 <= amount <= MAX_AMOUNT:
        raise ValueError("Transaction amount is out of range.")

    return time, amount


def get_prediction(time, amount):
    """
    Predict whether a transaction is fraudulent.
    """

    # Create input DataFrame
    features = pd.DataFrame({
        "Time": [time],
        "Amount": [amount]
    })

    # Predict
    prediction = int(model.predict(features)[0])

    message = "Fraud" if prediction == 1 else "Not Fraud"

    confidence = 100.0
    fraud_probability = 0.0

    # If model supports probabilities
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(features)[0]

        classes = list(model.classes_)

        fraud_index = classes.index(1)

        fraud_probability = float(probabilities[fraud_index] * 100)

        if prediction == 1:
            confidence = fraud_probability
        else:
            confidence = 100 - fraud_probability

    return {
        "message": message,
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "fraud_probability": round(fraud_probability, 2)
    }


# ---------------- Home Page ---------------- #

@app.route("/")
def home():
    return render_template("index.html")


# ---------------- Form Submit ---------------- #

@app.route("/submit", methods=["POST"])
def submit():

    try:
        time, amount = parse_inputs(
            request.form.get("time"),
            request.form.get("amt")
        )

    except (TypeError, ValueError):

        return render_template(
            "index.html",
            error="Please enter valid transaction details."
        )

    return redirect(
        url_for(
            "result",
            time=time,
            amt=amount
        )
    )


# ---------------- Result Page ---------------- #

@app.route("/result")
def result():

    try:
        time, amount = parse_inputs(
            request.args.get("time"),
            request.args.get("amt")
        )

    except (TypeError, ValueError):

        return render_template(
            "index.html",
            error="Please submit transaction details first."
        )

    prediction = get_prediction(time, amount)

    return render_template(
        "result.html",
        result=prediction,
        time=time,
        amount=amount
    )


# ---------------- REST API ---------------- #

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "message": "No JSON data received."
        }), 400

    try:

        time, amount = parse_inputs(data["time"], data["amt"])

    except (KeyError, TypeError, ValueError):

        return jsonify({
            "message": "Invalid input."
        }), 400

    prediction = get_prediction(time, amount)

    return jsonify(prediction)


# ---------------- Error Handlers ---------------- #

@app.errorhandler(413)
def payload_too_large(error):
    return jsonify({"message": "Request body too large."}), 413


@app.errorhandler(500)
def internal_error(error):
    app.logger.exception("Unhandled error")

    if request.path == "/predict":
        return jsonify({"message": "Internal server error."}), 500

    return render_template(
        "index.html",
        error="Something went wrong. Please try again."
    ), 500


# ---------------- Run App ---------------- #

if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG") == "1"

    # Never expose the interactive debugger on a public interface
    default_host = "127.0.0.1" if debug else "0.0.0.0"

    app.run(
        host=os.environ.get("HOST", default_host),
        port=int(os.environ.get("PORT", 5001)),
        debug=debug
    )
