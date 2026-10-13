"""Select chronological training, validation, and test periods."""

import pandas as pd


def chronological_split(
    features: pd.DataFrame, validation_days: int = 30, test_days: int = 30
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Use shared calendar cutoffs so the same date never crosses partitions."""
    if features.empty or validation_days < 1 or test_days < 1:
        raise ValueError("Provide data and positive validation/test day counts.")
    if features["date"].isna().any():
        raise ValueError("Split dates must not be missing.")

    # Include the last observed day, so 30 test days means subtracting 29 days.
    test_start = features["date"].max() - pd.Timedelta(days=test_days - 1)
    validation_start = test_start - pd.Timedelta(days=validation_days)
    ordered = features.sort_values(["date", "product_id"])
    train = ordered.loc[ordered["date"] < validation_start].copy()
    validation = ordered.loc[
        (ordered["date"] >= validation_start) & (ordered["date"] < test_start)
    ].copy()
    test = ordered.loc[ordered["date"] >= test_start].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("The split must leave training, validation, and test rows.")
    return train, validation, test
