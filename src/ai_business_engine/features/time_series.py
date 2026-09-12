"""Build features from past sales, separately for each product."""

import pandas as pd


def add_time_series_features(sales: pd.DataFrame) -> pd.DataFrame:
    """Accept validated daily sales from load_sales and retain warm-up rows."""
    featured = sales.sort_values(["product_id", "date"]).reset_index(drop=True).copy()
    grouped_sales = featured.groupby("product_id")["units_sold"]
    featured["sales_lag_1"] = grouped_sales.shift(1)
    featured["sales_lag_7"] = grouped_sales.shift(7)
    # Shift BEFORE rolling: today's target must never appear in today's inputs.
    # Grouping prevents one product's history from spilling into another's.
    featured["rolling_mean_7"] = grouped_sales.transform(
        lambda history: history.shift(1).rolling(window=7, min_periods=7).mean()
    )
    # Missing features in the first seven days are expected: no history exists yet.
    return featured
