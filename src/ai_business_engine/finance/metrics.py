"""Calculate profit and summary metrics from validated finance records."""

import pandas as pd


def add_profit_columns(finance: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with calculated profit and percentage profit_margin.

    Use validated numerical records from load_finance. This also works with
    monthly revenue/expense totals. Existing derived columns are recalculated.
    """
    result = finance.copy()
    result["profit"] = result["revenue"] - result["expenses"]
    # Replace a zero denominator with a missing value BEFORE dividing. Margin
    # is undefined at zero revenue, even when profit is also zero. Profit itself
    # still exists: revenue=0 and expenses=100 means profit=-100.
    denominator = result["revenue"].where(result["revenue"] != 0)
    result["profit_margin"] = result["profit"] / denominator * 100
    return result


def summarize_finances(finance: pd.DataFrame) -> dict[str, float | str | None]:
    """Summarize reported days; use the latest dated snapshot for balances."""
    if finance.empty:
        raise ValueError("Cannot summarize empty finance data.")
    daily = add_profit_columns(finance).sort_values("date")
    latest = daily.iloc[-1]
    defined_margins = daily["profit_margin"].dropna()
    summary = {
        "total_revenue": float(daily["revenue"].sum()),
        "total_expenses": float(daily["expenses"].sum()),
        "total_profit": float(daily["profit"].sum()),
        # Overall margin weights days by revenue. Preserve average daily margin
        # below as a separate measure for existing callers.
        "operating_margin": (float(daily["profit"].sum() / daily["revenue"].sum() * 100)
                             if daily["revenue"].sum() != 0 else None),
        "latest_cash_balance": float(latest["cash_balance"]),
        "latest_cash_balance_date": latest["date"].date().isoformat(),
        # This is the arithmetic average of defined DAILY margins, not the
        # revenue-weighted margin calculated from total profit / total revenue.
        "average_profit_margin": float(defined_margins.mean()) if not defined_margins.empty else None,
    }
    if "inventory_value" in daily.columns:
        recorded_inventory = daily.dropna(subset=["inventory_value"])
        # An omitted inventory value means unknown, not zero. Return the latest
        # actual inventory observation and its date, which may precede cash's.
        summary["latest_inventory_value"] = None
        summary["latest_inventory_value_date"] = None
        if not recorded_inventory.empty:
            inventory = recorded_inventory.iloc[-1]
            summary["latest_inventory_value"] = float(inventory["inventory_value"])
            summary["latest_inventory_value_date"] = inventory["date"].date().isoformat()
    return summary
