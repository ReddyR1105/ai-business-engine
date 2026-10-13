"""Validate a company-supplied stock snapshot without inventing missing stock."""

from math import isfinite
from pathlib import Path
from typing import IO

import pandas as pd


def load_inventory(source: str | Path | IO) -> pd.DataFrame:
    try:
        data = pd.read_csv(source, dtype={"product_id": "string"})
    except pd.errors.EmptyDataError as error:
        raise ValueError("Inventory CSV must contain product_id and current_stock.") from error
    required = ["product_id", "current_stock"]
    if not set(required).issubset(data.columns):
        raise ValueError("Inventory requires product_id and current_stock columns.")
    optional = ["unit_cost", "safety_stock", "incoming_stock"]
    data = data[[column for column in required + optional if column in data]].copy()
    data = data.replace(r"^\s*$", float("nan"), regex=True)
    if data.empty or data[required].isna().any().any():
        raise ValueError("Inventory must have rows and no missing product_id/current_stock.")
    if data["product_id"].duplicated().any():
        raise ValueError("Inventory needs exactly one snapshot row per product_id.")
    for column in ["current_stock"] + optional:
        if column not in data:
            data[column] = float("nan")
        try:
            data[column] = pd.to_numeric(data[column], errors="raise").astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Inventory {column} must be numeric.") from error
        if not data[column].dropna().map(isfinite).all() or (data[column] < 0).any():
            raise ValueError(f"Inventory {column} must be finite and nonnegative.")
    # Unknown optional values stay NaN until the user explicitly makes an assumption.
    return data.sort_values("product_id").reset_index(drop=True)
