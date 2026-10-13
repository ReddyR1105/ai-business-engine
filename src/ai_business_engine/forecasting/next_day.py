"""Forecast one genuinely unobserved day, using explicitly supplied inputs."""

from io import StringIO
from math import isfinite

import pandas as pd

from ai_business_engine.forecasting.service import ForecastExperiment
from ai_business_engine.ingestion.sales import load_sales
from ai_business_engine.models.baselines.moving_average import predict as baseline
from ai_business_engine.models.neural.mlp import predict as neural


def next_day_features(sales: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    """Require one future date/price/promotion row for every historical product.

    All products must be observed through the same day. A missing day is not a
    zero-sale day. Revalidation also protects callers outside the upload UI.
    """
    sales = load_sales(StringIO(sales.to_csv(index=False)))
    last_dates = sales.groupby("product_id")["date"].max()
    if last_dates.nunique() != 1:
        raise ValueError("All products must have sales through the same latest date.")
    required = ["date", "product_id", "price", "promotion"]
    if not set(required).issubset(future.columns):
        raise ValueError("Future inputs require date, product_id, price, promotion.")
    future = future[required].copy()
    future["date"] = pd.to_datetime(future["date"], format="%Y-%m-%d", errors="coerce")
    future["product_id"] = future["product_id"].astype("string")
    next_date = last_dates.iloc[0] + pd.Timedelta(days=1)
    if future.empty or future.isna().any().any() or not future["date"].eq(next_date).all():
        raise ValueError(f"Supply complete inputs for exactly {next_date.date()}.")
    if future["product_id"].duplicated().any() or set(future["product_id"]) != set(last_dates.index):
        raise ValueError("Future inputs must contain every sales product exactly once, with no extra IDs.")
    for column in ("price", "promotion"):
        future[column] = pd.to_numeric(future[column], errors="coerce")
        if not future[column].map(isfinite).all():
            raise ValueError(f"Future {column} must contain finite numbers.")
    if future["price"].le(0).any() or not future["promotion"].isin([0, 1]).all():
        raise ValueError("Future price must be positive and promotion must be 0 or 1.")

    rows = []
    for product, history in sales.groupby("product_id"):
        history = history.sort_values("date")
        if len(history) < 7:
            raise ValueError(f"{product} needs at least seven consecutive observed days.")
        recent = history["units_sold"].tail(7)
        rows.append({"product_id": product, "sales_lag_1": recent.iloc[-1],
                     "sales_lag_7": recent.iloc[0], "rolling_mean_7": recent.mean()})
    # No target is invented for the future day. Only yesterday and older sales
    # contribute to lags, plus the user's known/planned future price and flag.
    return future.merge(pd.DataFrame(rows), on="product_id", validate="one_to_one").sort_values("product_id")


def forecast_next_day(sales: pd.DataFrame, future: pd.DataFrame,
                      experiment: ForecastExperiment) -> pd.DataFrame:
    features = next_day_features(sales, future)
    output = features[["date", "product_id", "price", "promotion"]].copy()
    output["moving_average"] = baseline(features)
    # Reuse the training-only scaler and validation-selected weights. Calling
    # predict never trains or updates weights, even though newer sales now exist.
    output["mlp"] = neural(experiment.training.model, experiment.preprocessor.transform(features)).tolist()
    return output.reset_index(drop=True)
