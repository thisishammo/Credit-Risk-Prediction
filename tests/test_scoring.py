"""API checks that do not require a fitted model, plus a live score when artifacts exist."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.app import app  # noqa: E402
from src.predict import ScoringError, validate_payload  # noqa: E402


class PayloadTests(unittest.TestCase):
    def test_missing_fields(self):
        with self.assertRaises(ScoringError):
            validate_payload({"loan_type": "Type_1"})

    def test_negative_amount(self):
        with self.assertRaises(ScoringError):
            validate_payload(
                {
                    "loan_type": "Type_1",
                    "Total_Amount": -5,
                    "Total_Amount_to_Repay": 10,
                    "disbursement_date": "2024-11-01",
                    "duration": 7,
                    "New_versus_Repeat": "New Loan",
                }
            )

    def test_duration_mismatch(self):
        with self.assertRaises(ScoringError):
            validate_payload(
                {
                    "loan_type": "Type_1",
                    "Total_Amount": 5000,
                    "Total_Amount_to_Repay": 5200,
                    "disbursement_date": "2024-11-01",
                    "due_date": "2024-11-20",
                    "duration": 7,
                    "New_versus_Repeat": "Repeat Loan",
                }
            )

    def test_malformed_json_and_valid_score(self):
        client = app.test_client()
        bad = client.post("/predict", data="not-json", content_type="application/json")
        self.assertEqual(bad.status_code, 400)

        missing = client.post("/predict", json={"loan_type": "Type_1"})
        self.assertEqual(missing.status_code, 400)
        self.assertIn("error", missing.get_json())

        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        if health.get_json()["status"] != "ok":
            self.skipTest("model artifacts are not trained yet")

        good = client.post(
            "/predict",
            json={
                "loan_type": "Type_1",
                "Total_Amount": 16477,
                "Total_Amount_to_Repay": 16642,
                "disbursement_date": "2024-11-01",
                "due_date": "2024-11-08",
                "duration": 7,
                "New_versus_Repeat": "Repeat Loan",
                "customer_id": 257244,
                "n_lenders": 1,
                "country_id": "Kenya",
            },
        )
        self.assertEqual(good.status_code, 200, good.get_json())
        body = good.get_json()
        self.assertIn(body["prediction"], (0, 1))
        self.assertGreaterEqual(body["default_probability"], 0)
        self.assertLessEqual(body["default_probability"], 1)
        self.assertIn(body["decision"], ("approve", "reprice_or_decline"))


if __name__ == "__main__":
    unittest.main()
