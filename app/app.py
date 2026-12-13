"""Score new loan applications with the saved default model."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flask import Flask, jsonify, render_template, request

from src.predict import ArtifactStore, ScoringError, score_record, validate_payload

app = Flask(__name__)
STORE = ArtifactStore()
MODEL_READY = False
MODEL_ERROR = ""

try:
    STORE.load()
    MODEL_READY = True
except FileNotFoundError as exc:
    MODEL_ERROR = str(exc)


@app.get("/")
def index():
    return render_template("index.html", model_ready=MODEL_READY)


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "ok" if MODEL_READY else "model_missing",
            "model": None if not MODEL_READY else STORE.spec.get("model_name"),
            "detail": MODEL_ERROR or None,
        }
    )


@app.post("/predict")
def predict():
    if not MODEL_READY:
        return jsonify({"error": MODEL_ERROR or "Model is not loaded."}), 503
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be JSON. Example: loan_type, Total_Amount, Total_Amount_to_Repay, disbursement_date, duration, New_versus_Repeat."}), 400
    try:
        record = validate_payload(payload)
        result = score_record(record, STORE)
    except ScoringError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("Scoring failed")
        return jsonify({"error": "The application could not be scored."}), 500
    return jsonify(result), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
