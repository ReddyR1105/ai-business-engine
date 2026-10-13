"""Build chronological tables that a future finance UI can display."""

import pandas as pd

from ai_business_engine.finance.metrics import add_profit_columns


def daily_trends(finance: pd.DataFrame) -> pd.DataFrame:
    """Return reported dates, amounts, balances, profit, and profit margin.

    Input comes from load_finance. Missing dates stay absent: a missing report
    does not prove revenue or expenses were zero on that day.
    """
    return add_profit_columns(finance).sort_values("date").reset_index(drop=True)


def monthly_trends(finance: pd.DataFrame) -> pd.DataFrame:
    """Sum reported revenue/expenses by calendar month; take its last cash snapshot."""
    daily = daily_trends(finance)
    # Period('2026-01') keeps both year and month, so January in different years
    # never gets combined. Grouping creates only months actually represented.
    months = daily["date"].dt.to_period("M").rename("month")
    monthly = daily.groupby(months, sort=True).agg(
        revenue=("revenue", "sum"),
        expenses=("expenses", "sum"),
        # Balances describe a point in time; summing daily cash would be wrong.
        cash_balance=("cash_balance", "last"),
        cash_balance_date=("date", "last"),
    ).reset_index()
    monthly["month"] = monthly["month"].dt.to_timestamp()
    # Recompute margin from monthly totals. Averaging daily percentages would
    # give each day equal weight even when their revenues are very different.
    monthly = add_profit_columns(monthly)
    return monthly[["month", "revenue", "expenses", "profit", "profit_margin",
                    "cash_balance", "cash_balance_date"]]
