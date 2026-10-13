"""Grounded, deterministic business observations with visible evidence."""

import pandas as pd

from ai_business_engine.finance.metrics import summarize_finances
from ai_business_engine.inventory.metrics import purchase_summary


def business_health(finance: pd.DataFrame | None = None, advice: pd.DataFrame | None = None) -> dict:
    alerts = []
    statements = []
    coverage = []

    def add(level, title, evidence, action):
        alerts.append({"priority": level, "title": title, "evidence": evidence, "consider": action})

    summary = None
    if finance is None or finance.empty:
        coverage.append("Financial health cannot be assessed without finance data.")
    else:
        ordered = finance.sort_values("date")
        summary = summarize_finances(ordered)
        start, end = ordered["date"].min().date(), ordered["date"].max().date()
        margin = summary["operating_margin"]
        margin_text = f"{margin:.1f}%" if margin is not None else "undefined (zero revenue)"
        statements.append(
            f"For reported days {start} to {end}, revenue is {summary['total_revenue']:,.2f}, "
            f"expenses {summary['total_expenses']:,.2f}, and operating surplus {summary['total_profit']:,.2f} "
            f"in the selected currency. Overall operating margin is {margin_text}."
        )
        statements.append(f"Latest reported cash is {summary['latest_cash_balance']:,.2f} as of {summary['latest_cash_balance_date']}.")
        if summary["total_profit"] < 0:
            add("High", "Negative operating surplus", f"Reported expenses exceed revenue by {-summary['total_profit']:,.2f} over {start}–{end}.",
                "Review the recorded cost drivers and revenue mix; confirm expense coverage.")
        if summary["latest_cash_balance"] < 0:
            add("High", "Negative reported cash", f"Cash is {summary['latest_cash_balance']:,.2f} on {end}.",
                "Verify current bank cash and upcoming obligations before considering purchases.")
        if len(ordered) > 1 and ordered["cash_balance"].iloc[-1] < ordered["cash_balance"].iloc[0]:
            fall = float(ordered["cash_balance"].iloc[0] - ordered["cash_balance"].iloc[-1])
            add("Medium", "Shrinking reported cash", f"Cash snapshots declined by {fall:,.2f} between {start} and {end}.",
                "Review cash timing. The supplied data does not explain all cash movements.")

        # Only compare two consecutive FULL reported months. Missing daily rows
        # are not zeros, and a partial month can falsely suggest an improvement.
        month = ordered["date"].dt.to_period("M")
        groups = [(period, group) for period, group in ordered.groupby(month)]
        full = [(period, group) for period, group in groups if len(group) == period.days_in_month]
        if len(full) >= 2 and full[-1][0] == full[-2][0] + 1:
            (old_period, old), (new_period, new) = full[-2:]
            old_daily, new_daily = old["expenses"].mean(), new["expenses"].mean()
            if new_daily > old_daily * 1.10:
                add("Medium", "Rising daily expenses", f"Average daily expenses: {old_daily:,.2f} in {old_period}, {new_daily:,.2f} in {new_period} (rule: >10% rise).",
                    "Review which supplied expenses changed before assuming the increase will continue.")
            old_margin = summarize_finances(old)["operating_margin"]
            new_margin = summarize_finances(new)["operating_margin"]
            if old_margin is not None and new_margin is not None and old_margin - new_margin > 5:
                add("Medium", "Falling operating margin", f"Margin fell from {old_margin:.1f}% ({old_period}) to {new_margin:.1f}% ({new_period}); rule: >5 percentage points.",
                    "Review pricing and reported cost changes; this is an observation, not a forecast.")
        else:
            coverage.append("Expense/margin trend alerts need two consecutive fully reported calendar months.")
        coverage.append("Surplus uses supplied expenses only. Accounts payable, receivables, debt, taxes, and other obligations are unknown.")

    if advice is None or advice.empty:
        coverage.append("Inventory risk cannot be assessed until dated forecasts and confirmed stock inputs are available.")
    else:
        purchases = purchase_summary(advice)
        forecast_date = advice["date"].dropna().max().date()
        shortages = int(advice["estimated_next_day_shortage"].gt(0).sum())
        statements.append(f"For {forecast_date}, {shortages} products have estimated next-day shortages; {purchases['products_with_shortfall']} have advisory shortfalls including safety stock.")
        if purchases["products_with_shortfall"]:
            add("Medium", "Inventory attention", f"{purchases['products_with_shortfall']} products have positive shortfalls for {forecast_date}.",
                "Review the dated stock assumptions and quantities; this is not a lead-time reorder plan.")
        if purchases["total_purchase_cost"] is None:
            coverage.append(f"Purchase cost is incomplete for {purchases['incomplete_products']} products; known subtotal {purchases['known_cost_subtotal']:,.2f} is not a complete budget.")
        elif summary is not None:
            cost = purchases["total_purchase_cost"]
            cash = summary["latest_cash_balance"]
            if cost > 0 and cost > cash:
                add("High", "Potential inventory cash exposure", f"Advisory purchase cost {cost:,.2f} exceeds cash {cash:,.2f} reported on {summary['latest_cash_balance_date']}.",
                    "Check current cash, data dates, payment timing, and unreported obligations; no purchase is authorized.")
        coverage.append("Cash and stock must describe the same company/currency; snapshot dates may differ. No solvency conclusion is possible from these files alone.")
    order = {"High": 0, "Medium": 1}
    alerts.sort(key=lambda row: order[row["priority"]])
    return {"summary": " ".join(statements) or "Upload data or use the labeled demonstration to see calculated observations.",
            "alerts": alerts, "coverage": coverage}
