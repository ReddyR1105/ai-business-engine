"""Load one company's daily financial totals and balance snapshots from a CSV."""

from math import isfinite
from pathlib import Path
from typing import IO

import pandas as pd


REQUIRED_COLUMNS = ["date", "revenue", "expenses", "cash_balance"]


def load_finance(path: str | Path | IO) -> pd.DataFrame:
    """Return validated daily records sorted by date, without changing the CSV.

    Each date represents one day's revenue/expenses and its closing balances.
    Missing days are allowed, but duplicate dates are ambiguous and rejected.
    """
    try:
        finance = pd.read_csv(path, dtype={"date": "string"})
    except pd.errors.EmptyDataError as error:
        raise ValueError("Finance CSV must contain a header and at least one row.") from error

    missing = sorted(set(REQUIRED_COLUMNS) - set(finance.columns))
    if missing:
        raise ValueError(f"Missing required finance columns: {missing}")
    columns = REQUIRED_COLUMNS.copy()
    if "inventory_value" in finance.columns:
        columns.append("inventory_value")
    # Ignore extra columns, including supplied profit/margin: those are always
    # calculated by our metrics module, never trusted as input.
    finance = finance[columns].copy()
    if finance.empty:
        raise ValueError("Finance CSV must contain at least one data row.")
    # Treat whitespace-only fields as missing as well as empty CSV fields.
    finance = finance.replace(r"^\s*$", float("nan"), regex=True)
    for column in REQUIRED_COLUMNS:
        if finance[column].isna().any():
            raise ValueError(f"Required column '{column}' contains missing values.")

    # A single explicit date format avoids ambiguous month/day interpretations.
    if not finance["date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Dates must use YYYY-MM-DD format.")
    try:
        finance["date"] = pd.to_datetime(finance["date"], format="%Y-%m-%d", errors="raise")
    except ValueError as error:
        raise ValueError("Dates must be valid calendar dates in YYYY-MM-DD format.") from error
    if finance["date"].isna().any():
        raise ValueError("Dates must not be missing.")
    if finance["date"].duplicated().any():
        raise ValueError("Use one row per date; duplicate finance dates are not allowed.")

    for column in columns[1:]:
        try:
            finance[column] = pd.to_numeric(finance[column], errors="raise").astype(float)
        except (ValueError, TypeError) as error:
            raise ValueError(f"Column '{column}' must contain numbers without currency symbols.") from error
        # Optional inventory can be unknown. Required financial fields cannot.
        if column in REQUIRED_COLUMNS and finance[column].isna().any():
            raise ValueError(f"Required column '{column}' contains missing values.")
        if not finance[column].dropna().map(isfinite).all():
            raise ValueError(f"Column '{column}' must contain finite numbers, not infinity.")
        if column in ["revenue", "expenses", "inventory_value"] and (finance[column] < 0).any():
            raise ValueError(f"Column '{column}' must not be negative.")
        # No nonnegative check for cash_balance: negative cash is valid input.

    return finance.sort_values("date").reset_index(drop=True)
