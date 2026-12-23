"""Population Stability Index (PSI) drift detector."""

from decimal import Decimal
import math
from numbers import Real
from typing import Any, Dict, List, Sequence


class FeatureDriftDetector:
    """Validate and compare two binned feature distributions."""

    _EPSILON = 0.0001

    @staticmethod
    def _normalize_distribution(
        distribution: Sequence[float], label: str
    ) -> List[float]:
        if not distribution:
            raise ValueError(f"{label} distribution must contain at least one bin")

        values = []
        for index, value in enumerate(distribution):
            if isinstance(value, bool) or not isinstance(value, (Real, Decimal)):
                raise TypeError(
                    f"{label} distribution bin {index} must be a real number or Decimal"
                )

            try:
                numeric_value = float(value)
            except (OverflowError, ValueError) as error:
                raise ValueError(
                    f"{label} distribution bin {index} must be representable "
                    "as a finite number"
                ) from error
            if not math.isfinite(numeric_value):
                raise ValueError(
                    f"{label} distribution bin {index} must be finite"
                )
            if numeric_value < 0:
                raise ValueError(
                    f"{label} distribution bin {index} must be non-negative"
                )
            values.append(numeric_value)

        scale = max(values)
        if scale <= 0:
            raise ValueError(f"{label} distribution total must be greater than zero")

        # Scale before summing so individually finite counts cannot overflow
        # while their normalized proportions remain representable.
        scaled_values = [value / scale for value in values]
        scaled_total = math.fsum(scaled_values)
        return [value / scaled_total for value in scaled_values]

    @classmethod
    def _calculate_psi_raw(
        cls, expected_dist: Sequence[float], actual_dist: Sequence[float]
    ) -> float:
        if len(expected_dist) != len(actual_dist):
            raise ValueError("expected and actual distributions must use the same bins")

        expected = cls._normalize_distribution(expected_dist, "expected")
        actual = cls._normalize_distribution(actual_dist, "actual")

        return math.fsum(
            (actual_value - expected_value)
            * math.log(actual_value / expected_value)
            for expected_value, actual_value in (
                (max(e, cls._EPSILON), max(a, cls._EPSILON))
                for e, a in zip(expected, actual)
            )
        )

    @classmethod
    def calculate_psi(
        cls, expected_dist: Sequence[float], actual_dist: Sequence[float]
    ) -> float:
        """Calculate PSI for matching histograms supplied as counts or proportions.

        Both distributions must describe the same non-empty set of bins. Values are
        normalized before comparison, and a small floor keeps zero-frequency bins
        finite without hiding malformed inputs.
        """
        return round(cls._calculate_psi_raw(expected_dist, actual_dist), 6)

    @classmethod
    def evaluate_drift(
        cls,
        feature_name: str,
        expected: Sequence[float],
        actual: Sequence[float],
    ) -> Dict[str, Any]:
        """Return the PSI score and the configured drift severity."""
        if not isinstance(feature_name, str):
            raise TypeError("feature_name must be a string")
        normalized_feature_name = feature_name.strip()
        if not normalized_feature_name:
            raise ValueError("feature_name must be a non-empty string")

        raw_psi = cls._calculate_psi_raw(expected, actual)
        psi_score = round(raw_psi, 6)
        status = "NORMAL"
        if raw_psi > 0.2:
            status = "SIGNIFICANT_DRIFT"
        elif raw_psi >= 0.1:
            status = "MODERATE_DRIFT"

        return {
            "feature": normalized_feature_name,
            "psi_score": psi_score,
            "status": status,
            "action_required": raw_psi > 0.2,
        }
