"""Forecast error metrics without a machine-learning library dependency."""

from collections.abc import Iterable
from math import isfinite, sqrt


def evaluate(actual: Iterable[float], predicted: Iterable[float]) -> dict[str, float]:
    """Compare paired values in their supplied order; WAPE is a percentage."""
    actual = [float(value) for value in actual]
    predicted = [float(value) for value in predicted]
    if not actual or len(actual) != len(predicted):
        raise ValueError("Actual and predicted values must have equal, nonzero length.")
    if not all(isfinite(value) for value in actual + predicted):
        raise ValueError("Metric inputs must contain only finite numbers.")

    errors = [abs(observed - forecast) for observed, forecast in zip(actual, predicted)]
    total_actual = sum(abs(value) for value in actual)
    return {
        # MAE is the average error in units sold.
        "MAE": sum(errors) / len(errors),
        # Squaring gives larger errors more influence than they have in MAE.
        "RMSE": sqrt(sum(error ** 2 for error in errors) / len(errors)),
        # WAPE compares total absolute error with total observed demand.
        # It is undefined when all actual sales are zero; report NaN explicitly.
        "WAPE": 100 * sum(errors) / total_actual if total_actual else float("nan"),
    }
