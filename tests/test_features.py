from decimal import Decimal
import math
from pathlib import Path
import subprocess
import sys
import unittest

from src.features.feature_pipeline import compute_user_features
from src.monitoring.drift_detector import FeatureDriftDetector
from src.rag.embedding_preparer import RAGDatasetPreparer


class FeaturePipelineTests(unittest.TestCase):
    def test_import_does_not_configure_application_logging(self):
        script = (
            "import logging\n"
            "assert not logging.getLogger().handlers\n"
            "import src.features.feature_pipeline\n"
            "assert not logging.getLogger().handlers\n"
        )

        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=10,
        )

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_module_demo_configures_progress_logging(self):
        result = subprocess.run(
            [sys.executable, "-m", "src.features.feature_pipeline"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=10,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Computing user feature aggregates", result.stderr)
        self.assertIn("Generated 2 feature records", result.stderr)

    def test_aggregates_transactions_by_user(self):
        transactions = [
            {"user_id": "u1", "amount": 100.0},
            {"user_id": "u1", "amount": 200.0},
            {"user_id": "u2", "amount": 600.0},
        ]

        features = compute_user_features(transactions)

        self.assertEqual(
            features,
            [
                {
                    "user_id": "u1",
                    "avg_order_value_30d": 150.0,
                    "total_transactions_30d": 2,
                    "high_value_customer": False,
                },
                {
                    "user_id": "u2",
                    "avg_order_value_30d": 600.0,
                    "total_transactions_30d": 1,
                    "high_value_customer": True,
                },
            ],
        )

    def test_rejects_non_list_input(self):
        with self.assertRaisesRegex(TypeError, "transactions must be a list"):
            compute_user_features(({"user_id": "u1", "amount": 10},))

    def test_rejects_non_mapping_transaction(self):
        with self.assertRaisesRegex(TypeError, "index 0 must be a dictionary"):
            compute_user_features(["not-a-transaction"])

    def test_rejects_missing_or_blank_user_id(self):
        for user_id in (None, "", "   ", 123):
            with self.subTest(user_id=user_id):
                with self.assertRaisesRegex(ValueError, "non-empty string user_id"):
                    compute_user_features([{"user_id": user_id, "amount": 10}])

    def test_rejects_missing_non_numeric_or_boolean_amount(self):
        for amount in (None, "10", True):
            with self.subTest(amount=amount):
                with self.assertRaisesRegex(TypeError, "amount must be a real number"):
                    compute_user_features([{"user_id": "u1", "amount": amount}])

    def test_rejects_non_finite_amount(self):
        for amount in (
            math.nan,
            math.inf,
            -math.inf,
            Decimal("NaN"),
            Decimal("sNaN"),
            Decimal("Infinity"),
            Decimal("-Infinity"),
            Decimal("1e9999"),
        ):
            with self.subTest(amount=amount):
                with self.assertRaisesRegex(ValueError, "amount must be finite"):
                    compute_user_features([{"user_id": "u1", "amount": amount}])

    def test_accepts_finite_decimal_amounts(self):
        features = compute_user_features([
            {"user_id": "u1", "amount": Decimal("0.10")},
            {"user_id": "u1", "amount": Decimal("0.20")},
            {"user_id": "u2", "amount": Decimal("600.00")},
        ])

        self.assertEqual(features, [
            {
                "user_id": "u1",
                "avg_order_value_30d": 0.15,
                "total_transactions_30d": 2,
                "high_value_customer": False,
            },
            {
                "user_id": "u2",
                "avg_order_value_30d": 600.0,
                "total_transactions_30d": 1,
                "high_value_customer": True,
            },
        ])

    def test_averages_large_finite_amounts_without_total_overflow(self):
        features = compute_user_features([
            {"user_id": "synthetic-large", "amount": 1e308},
            {"user_id": "synthetic-large", "amount": 1e308},
        ])

        self.assertEqual(features, [{
            "user_id": "synthetic-large",
            "avg_order_value_30d": 1e308,
            "total_transactions_30d": 2,
            "high_value_customer": True,
        }])


class ExistingCapabilityTests(unittest.TestCase):
    def test_drift_normal(self):
        result = FeatureDriftDetector.evaluate_drift(
            "order_amt", [0.2, 0.3, 0.5], [0.21, 0.29, 0.50]
        )

        self.assertEqual(result["status"], "NORMAL")
        self.assertFalse(result["action_required"])

    def test_drift_detected(self):
        result = FeatureDriftDetector.evaluate_drift(
            "order_amt", [0.1, 0.2, 0.7], [0.7, 0.2, 0.1]
        )

        self.assertTrue(result["action_required"])

    def test_rag_preparation(self):
        records = RAGDatasetPreparer.prepare_dataset(
            [{"id": "doc-1", "text": "A sufficiently detailed synthetic record."}]
        )

        self.assertEqual(records[0]["doc_id"], "doc-1")
        self.assertTrue(records[0]["is_rag_ready"])


if __name__ == "__main__":
    unittest.main()
