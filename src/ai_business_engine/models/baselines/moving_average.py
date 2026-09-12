"""A baseline that requires no fitted parameters or training loop."""

import pandas as pd


def predict(features: pd.DataFrame) -> pd.Series:
    """Predict each row's demand using its previous seven observed sales days.

    Input must come from add_time_series_features with warm-up rows removed.
    Fractional predictions are useful expected demand, so we do not round them.
    """
    averages = features["rolling_mean_7"]
    if averages.isna().any():
        raise ValueError("Each prediction needs seven days of sales history.")
    return averages.copy().rename("predicted_units_sold")
