from pathlib import Path
import logging
import math
import os
import pickle

import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, jsonify
from werkzeug.exceptions import BadRequest, HTTPException, UnsupportedMediaType

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s"
)

logger = logging.getLogger(__name__)

# Initialize Flask
app = Flask(__name__)

# Load trained model
MODEL_PATH = Path(__file__).parent / "transaction_fraud_detection_model.pkl"


class InvalidInputError(ValueError):
    """Raised when transaction input cannot be used for a prediction."""


class PredictionError(RuntimeError):
    """Raised when the model fails to produce a prediction."""


def load_model(path=MODEL_PATH):
    """
    Load the pickled model, failing loudly with the underlying cause.
    """

    try:
        with open(path, "rb") as file:
            return pickle.load(file)

    except FileNotFoundError as exc:
        raise RuntimeError(f"Model file not found: {path}") from exc

    except OSError as exc:
        raise RuntimeError(f"Model file could not be read: {path}") from exc

    except Exception as exc:
        raise RuntimeError(
            f"Model file is corrupt or incompatible: {path}"
        ) from exc


model = load_model()


def parse_transaction_input(time_value, amount_value):
    """
    Validate raw request values and return them as finite floats.
    """

    parsed = {}

    for name, label, raw in (
        ("time", "transaction time", time_value),
        ("amount", "transaction amount", amount_value)
    ):

        if raw is None or (isinstance(raw, str) and not raw.strip()):
            raise InvalidInputError(f"Missing {label}.")

        try:
            value = float(raw)

        except (TypeError, ValueError) as exc:
            raise InvalidInputError(f"The {label} must be a number.") from exc

        if not math.isfinite(value):
            raise InvalidInputError(f"The {label} must be a finite number.")

        if value < 0:
            raise InvalidInputError(f"The {label} cannot be negative.")

        parsed[name] = value

    return parsed["time"], parsed["amount"]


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
    try:
        prediction = int(model.predict(features)[0])

    except Exception as exc:
        raise PredictionError("The model failed to score the transaction.") from exc

    message = "Fraud" if prediction == 1 else "Not Fraud"

    confidence = 100.0
    fraud_probability = 0.0

    # If model supports probabilities
    if hasattr(model, "predict_proba"):

        try:
            probabilities = model.predict_proba(features)[0]

            classes = list(model.classes_)

            fraud_index = classes.index(1)

        except Exception:
            # Probabilities are optional detail, so degrade instead of failing,
            # but never hide the reason.
            logger.warning(
                "Could not compute fraud probability for the loaded model.",
                exc_info=True
            )

        else:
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
        time, amount = parse_transaction_input(
            request.form.get("time"),
            request.form.get("amt")
        )

    except InvalidInputError as exc:

        logger.info("Rejected form submission: %s", exc)

        return render_template("index.html", error=str(exc)), 400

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
        time, amount = parse_transaction_input(
            request.args.get("time"),
            request.args.get("amt")
        )

    except InvalidInputError as exc:

        logger.info("Rejected result request: %s", exc)

        return render_template(
            "index.html",
            error="Please submit valid transaction details first."
        ), 400

    try:
        prediction = get_prediction(time, amount)

    except PredictionError:

        logger.exception("Prediction failed for time=%s amount=%s", time, amount)

        return render_template(
            "index.html",
            error="The prediction service is unavailable. Please try again."
        ), 500

    return render_template(
        "result.html",
        result=prediction,
        time=time,
        amount=amount
    )


# ---------------- REST API ---------------- #

@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

    except UnsupportedMediaType as exc:

        logger.info("Rejected /predict request with wrong content type: %s", exc)

        return jsonify({
            "message": "Request must use Content-Type: application/json."
        }), 415

    except BadRequest as exc:

        logger.info("Rejected /predict request with malformed JSON: %s", exc)

        return jsonify({"message": "Request body is not valid JSON."}), 400

    if not isinstance(data, dict):
        return jsonify({
            "message": "Request body must be a JSON object."
        }), 400

    try:
        time, amount = parse_transaction_input(
            data.get("time"),
            data.get("amt")
        )

    except InvalidInputError as exc:

        logger.info("Rejected /predict request: %s", exc)

        return jsonify({"message": str(exc)}), 400

    try:
        return jsonify(get_prediction(time, amount))

    except PredictionError as exc:

        logger.exception("Prediction failed for time=%s amount=%s", time, amount)

        return jsonify({"message": str(exc)}), 500


# ---------------- Error Handlers ---------------- #

@app.errorhandler(404)
def handle_not_found(error):

    if request.path.startswith("/predict"):
        return jsonify({"message": "Not found."}), 404

    return render_template("index.html", error="Page not found."), 404


@app.errorhandler(Exception)
def handle_unexpected_error(error):

    if isinstance(error, HTTPException):
        return error

    logger.exception("Unhandled error while serving %s", request.path)

    if request.path.startswith("/predict"):
        return jsonify({"message": "Internal server error."}), 500

    return render_template(
        "index.html",
        error="Something went wrong. Please try again."
    ), 500


# ---------------- Run App ---------------- #

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5001)),
        debug=os.environ.get("FLASK_DEBUG") == "1"
    )
