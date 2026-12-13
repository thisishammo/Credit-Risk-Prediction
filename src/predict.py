"""Score one loan application with the saved pipeline."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.features import application_frame
from src.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.utils import MODELS_DIR, read_json

REQUIRED_FIELDS = (
    "loan_type",
    "Total_Amount",
    "Total_Amount_to_Repay",
    "disbursement_date",
    "duration",
    "New_versus_Repeat",
)
REPEAT_VALUES = {"New Loan", "Repeat Loan"}


class ScoringError(ValueError):
    """The payload cannot be scored. The API turns this into HTTP 400."""


class ArtifactStore:
    def __init__(self, models_dir: Path | None = None):
        self.models_dir = models_dir or MODELS_DIR
        self.pipeline = None
        self.spec = None
        self.snapshot = None
        self.macro = None

    def load(self) -> "ArtifactStore":
        full = self.models_dir / "full_pipeline.pkl"
        if not full.exists():
            raise FileNotFoundError(
                "Trained pipeline not found. Run `python -m src.train` first."
            )
        self.pipeline = joblib.load(full)
        self.spec = read_json(self.models_dir / "feature_spec.json")
        self.snapshot = pd.read_csv(self.models_dir / "customer_history.csv")
        self.macro = pd.read_csv(self.models_dir / "macro_lookup.csv")
        return self


def validate_payload(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ScoringError("Request body must be a JSON object.")
    missing = [field for field in REQUIRED_FIELDS if payload.get(field) in (None, "")]
    if missing:
        raise ScoringError(f"Missing required fields: {', '.join(missing)}.")

    record = dict(payload)
    if record["New_versus_Repeat"] not in REPEAT_VALUES:
        raise ScoringError("New_versus_Repeat must be 'New Loan' or 'Repeat Loan'.")
    try:
        record["Total_Amount"] = float(record["Total_Amount"])
        record["Total_Amount_to_Repay"] = float(record["Total_Amount_to_Repay"])
        record["duration"] = int(record["duration"])
    except (TypeError, ValueError) as exc:
        raise ScoringError("Amount fields must be numbers and duration must be a whole number of days.") from exc
    if record["Total_Amount"] <= 0:
        raise ScoringError("Total_Amount must be greater than zero.")
    if record["Total_Amount_to_Repay"] < 0:
        raise ScoringError("Total_Amount_to_Repay cannot be negative.")
    if record["duration"] <= 0 or record["duration"] > 3650:
        raise ScoringError("duration must be a positive number of days.")

    try:
        disbursement = pd.Timestamp(record["disbursement_date"])
    except (ValueError, TypeError) as exc:
        raise ScoringError("disbursement_date must be a date, for example 2024-11-01.") from exc
    if pd.isna(disbursement):
        raise ScoringError("disbursement_date must be a date, for example 2024-11-01.")
    record["disbursement_date"] = str(disbursement.date())

    due_raw = record.get("due_date")
    if due_raw not in (None, ""):
        try:
            due = pd.Timestamp(due_raw)
        except (ValueError, TypeError) as exc:
            raise ScoringError("due_date must be a date, for example 2024-11-08.") from exc
        if pd.isna(due):
            raise ScoringError("due_date must be a date, for example 2024-11-08.")
        delta = int((due - disbursement).days)
        if delta != record["duration"]:
            raise ScoringError(
                f"duration is {record['duration']} days but due_date is {delta} days after disbursement."
            )
        record["due_date"] = str(due.date())

    if record.get("customer_id") not in (None, ""):
        try:
            record["customer_id"] = int(record["customer_id"])
        except (TypeError, ValueError) as exc:
            raise ScoringError("customer_id must be an integer.") from exc
    else:
        record["customer_id"] = None

    if record.get("n_lenders") not in (None, ""):
        try:
            record["n_lenders"] = int(record["n_lenders"])
        except (TypeError, ValueError) as exc:
            raise ScoringError("n_lenders must be an integer.") from exc
        if record["n_lenders"] < 1:
            raise ScoringError("n_lenders must be at least 1.")
    else:
        record["n_lenders"] = 1

    if not str(record.get("loan_type", "")).strip():
        raise ScoringError("loan_type is required.")
    record["country_id"] = record.get("country_id") or "Kenya"
    return record


def score_record(record: dict, store: ArtifactStore) -> dict:
    frame, history_status = application_frame(record, store.snapshot, store.macro)
    columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    proba = float(store.pipeline.predict_proba(frame[columns])[:, 1][0])
    threshold = float(store.spec["threshold"])
    flagged = proba >= threshold
    decision = "reprice_or_decline" if flagged else "approve"
    if flagged:
        guidance = (
            "Default probability is at or above the operating threshold. "
            "Do not disburse at the standard price; reprice the fee or decline."
        )
    else:
        guidance = (
            "Default probability is below the operating threshold. "
            "The application screens as repay under the current rule."
        )
    return {
        "prediction": int(flagged),
        "default_probability": round(proba, 6),
        "threshold": round(threshold, 6),
        "decision": decision,
        "guidance": guidance,
        "model": store.spec["model_name"],
        "history_status": history_status,
        "target_meaning": "prediction 1 means the borrower is flagged as a default risk",
    }
