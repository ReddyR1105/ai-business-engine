"""Assumption-based arithmetic, not predictions or financial transactions."""

from math import isfinite

import pandas as pd

from ai_business_engine.finance.metrics import summarize_finances


def operating_scenario(finance: pd.DataFrame, revenue_change_pct: float = 0, expenses_change_pct: float = 0) -> dict:
    for value in [revenue_change_pct, expenses_change_pct]:
        if not isfinite(value) or value < -100:
            raise ValueError("Scenario changes must be finite and at least -100%.")
    baseline = summarize_finances(finance)
    revenue = baseline["total_revenue"] * (1 + revenue_change_pct / 100)
    expenses = baseline["total_expenses"] * (1 + expenses_change_pct / 100)
    profit = revenue - expenses
    return {"revenue": revenue, "expenses": expenses, "operating_surplus": profit,
            "operating_margin": 100 * profit / revenue if revenue else None,
            "change_in_surplus": profit - baseline["total_profit"]}


def purchase_scenario(cash_balance: float, purchase_cost: float) -> dict:
    if not isfinite(cash_balance) or not isfinite(purchase_cost) or purchase_cost < 0:
        raise ValueError("Supply finite cash and a nonnegative purchase cost.")
    # Assumes an immediate full cash payment and no other inflows/outflows.
    # Do not deduct the same purchase as an expense or infer inventory accounting.
    return {"starting_cash": cash_balance, "purchase_cost": purchase_cost,
            "cash_after_purchase": cash_balance - purchase_cost}
