from decimal import Decimal
import math
import unittest

from src.monitoring.drift_detector import FeatureDriftDetector


class FeatureDriftDetectorTests(unittest.TestCase):
    def test_accepts_counts_and_normalizes_them(self):
        count_score = FeatureDriftDetector.calculate_psi([20, 30, 50], [21, 29, 50])
        proportion_score = FeatureDriftDetector.calculate_psi(
            [0.2, 0.3, 0.5], [0.21, 0.29, 0.5]
        )

        self.assertEqual(count_score, proportion_score)

    def test_accepts_finite_decimal_bins(self):
        decimal_score = FeatureDriftDetector.calculate_psi(
            [Decimal("20"), Decimal("30"), Decimal("50")],
            [Decimal("21"), Decimal("29"), Decimal("50")],
        )
        float_score = FeatureDriftDetector.calculate_psi(
            [20.0, 30.0, 50.0], [21.0, 29.0, 50.0]
        )

        self.assertEqual(decimal_score, float_score)

    def test_large_finite_counts_normalize_without_total_overflow(self):
        count_score = FeatureDriftDetector.calculate_psi(
            [1e308, 1e308], [9e307, 1.1e308]
        )
        proportion_score = FeatureDriftDetector.calculate_psi(
            [0.5, 0.5], [0.45, 0.55]
        )

        self.assertEqual(count_score, proportion_score)
        self.assertTrue(math.isfinite(count_score))

    def test_unrepresentable_integer_bins_return_a_clear_validation_error(self):
        with self.assertRaisesRegex(ValueError, "representable as a finite number"):
            FeatureDriftDetector.calculate_psi([10**400, 1], [1, 1])

    def test_zero_frequency_bins_produce_a_finite_score(self):
        score = FeatureDriftDetector.calculate_psi([0, 50, 50], [10, 40, 50])

        self.assertTrue(math.isfinite(score))
        self.assertGreater(score, 0)

    def test_rejects_mismatched_bins_instead_of_truncating(self):
        with self.assertRaisesRegex(ValueError, "same bins"):
            FeatureDriftDetector.calculate_psi([0.5, 0.5], [0.2, 0.3, 0.5])

    def test_rejects_empty_distributions(self):
        with self.assertRaisesRegex(ValueError, "at least one bin"):
            FeatureDriftDetector.calculate_psi([], [])

    def test_rejects_zero_total_distribution(self):
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            FeatureDriftDetector.calculate_psi([0, 0], [0.5, 0.5])

    def test_rejects_negative_values(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            FeatureDriftDetector.calculate_psi([0.6, -0.1], [0.5, 0.5])

    def test_rejects_non_finite_values(self):
        for invalid_value in (
            math.nan,
            math.inf,
            -math.inf,
            Decimal("NaN"),
            Decimal("sNaN"),
            Decimal("Infinity"),
            Decimal("-Infinity"),
        ):
            with self.subTest(invalid_value=invalid_value):
                with self.assertRaisesRegex(ValueError, "finite"):
                    FeatureDriftDetector.calculate_psi(
                        [0.5, invalid_value], [0.5, 0.5]
                    )

    def test_rejects_boolean_bins(self):
        with self.assertRaisesRegex(TypeError, "real number"):
            FeatureDriftDetector.calculate_psi([True, 1], [1, 1])

    def test_preserves_significant_drift_classification(self):
        result = FeatureDriftDetector.evaluate_drift(
            "order_amount", [10, 20, 70], [70, 20, 10]
        )

        self.assertEqual(result["status"], "SIGNIFICANT_DRIFT")
        self.assertTrue(result["action_required"])

    def test_normalizes_feature_name_for_traceable_monitoring_records(self):
        result = FeatureDriftDetector.evaluate_drift(
            "  synthetic_order_amount\t",
            [10, 20, 70],
            [11, 19, 70],
        )

        self.assertEqual(result["feature"], "synthetic_order_amount")

    def test_rejects_missing_blank_and_non_string_feature_names(self):
        for feature_name in (None, 123, False, [], {}):
            with self.subTest(feature_name=feature_name):
                with self.assertRaisesRegex(TypeError, "must be a string"):
                    FeatureDriftDetector.evaluate_drift(
                        feature_name, [0.5, 0.5], [0.5, 0.5]
                    )

        for feature_name in ("", "   ", "\t\n"):
            with self.subTest(feature_name=feature_name):
                with self.assertRaisesRegex(ValueError, "non-empty string"):
                    FeatureDriftDetector.evaluate_drift(
                        feature_name, [0.5, 0.5], [0.5, 0.5]
                    )

    def test_classifies_thresholds_before_rounding_the_reported_score(self):
        cases = (
            (
                [0.655474316278146, 0.34452568372185405],
                "NORMAL",
                False,
                0.1,
            ),
            (
                [0.7161327730440197, 0.28386722695598027],
                "SIGNIFICANT_DRIFT",
                True,
                0.2,
            ),
        )
        for actual, expected_status, expected_action, reported_score in cases:
            with self.subTest(actual=actual):
                result = FeatureDriftDetector.evaluate_drift(
                    "synthetic_feature", [0.5, 0.5], actual
                )

                self.assertEqual(result["psi_score"], reported_score)
                self.assertEqual(result["status"], expected_status)
                self.assertIs(result["action_required"], expected_action)


if __name__ == "__main__":
    unittest.main()
