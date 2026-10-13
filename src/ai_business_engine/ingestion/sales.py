"""Load the daily retail sales format used by the first experiment."""

from math import isfinite
from pathlib import Path
from typing import IO

import pandas as pd


def load_sales(path: str | Path | IO) -> pd.DataFrame:
    """Load, validate, and sort sales; reject gaps rather than inventing sales."""
    try:
        sales = pd.read_csv(path, dtype={"product_id": "string"})
    except pd.errors.EmptyDataError as error:
        raise ValueError("Sales CSV must contain a header and daily records.") from error
    required = ["date", "product_id", "units_sold", "price", "promotion"]
    missing = set(required) - set(sales.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    sales = sales[required].copy()
    if sales.empty or sales.isna().any().any():
        raise ValueError("Sales must be nonempty and contain no missing values.")
    if sales["product_id"].str.strip().eq("").any():
        raise ValueError("Product IDs must not be blank.")

    sales["date"] = pd.to_datetime(sales["date"], format="%Y-%m-%d", errors="raise")
    if sales["date"].isna().any():
        raise ValueError("Sales dates must not be missing.")
    for column in ["units_sold", "price", "promotion"]:
        sales[column] = pd.to_numeric(sales[column], errors="raise")
        if not sales[column].map(isfinite).all():
            raise ValueError(f"{column} must contain only finite numbers.")
    if (sales["units_sold"] < 0).any() or (sales["price"] <= 0).any():
        raise ValueError("Sales must be nonnegative and prices must be positive.")
    if not sales["promotion"].isin([0, 1]).all():
        raise ValueError("Promotion must be 0 or 1.")
    if sales.duplicated(["product_id", "date"]).any():
        raise ValueError("Each product must have only one row per date.")

    sales = sales.sort_values(["product_id", "date"]).reset_index(drop=True)
    gaps = sales.groupby("product_id")["date"].diff().dropna()
    if not gaps.eq(pd.Timedelta(days=1)).all():
        raise ValueError("Each product must have consecutive daily observations.")
    return sales
