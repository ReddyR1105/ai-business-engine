"""Grounded CFO-style observations and user-adjustable assumptions."""

import streamlit as st

from ai_business_engine.decisions.cfo import business_health
from ai_business_engine.decisions.scenarios import operating_scenario, purchase_scenario
from ai_business_engine.finance.metrics import summarize_finances
from ai_business_engine.inventory.metrics import purchase_summary
from ai_business_engine.ui.common import current_advice, money


def report(workspace: dict) -> dict:
    advice = current_advice(workspace) if workspace["context_confirmed"] else None
    return business_health(workspace.get("finance"), advice)


def render(workspace: dict) -> None:
    st.title("AI CFO • Explainable Advisory")
    st.caption("Deterministic Python rules, not a conversational AI or a qualified CFO. Read-only: no transactions, record edits, or purchases.")
    health = report(workspace)
    st.write(health["summary"])
    if not workspace["context_confirmed"]:
        st.info("Confirm matching business and currency in Data Upload to connect inventory and cash observations.")
    if health["alerts"]:
        st.dataframe(health["alerts"], hide_index=True)
    else:
        st.info("No configured alert was triggered by the available data. This is not a clean bill of financial health.")
    with st.expander("Data coverage and assumptions", expanded=True):
        for note in health["coverage"]:
            st.write("• " + note)
    frame = workspace.get("finance")
    if frame is None:
        return
    st.subheader("What-if: revenue and expenses")
    st.caption("Scenarios change the reported period's totals. They are assumptions, not predictions, and do not imply cash receipts or payments.")
    prefix = "demo" if workspace["demo"] else "business"
    revenue_change = st.slider("Revenue change (%)", -100, 100, 10, key=f"{prefix}_revenue_change")
    expenses_change = st.slider("Expenses change (%)", -100, 100, 0, key=f"{prefix}_expenses_change")
    scenario = operating_scenario(frame, revenue_change_pct=revenue_change, expenses_change_pct=expenses_change)
    st.dataframe([scenario], hide_index=True)
    st.subheader("What-if: proposed purchase paid immediately")
    summary = summarize_finances(frame)
    advice = current_advice(workspace) if workspace["context_confirmed"] else None
    cost = purchase_summary(advice)["total_purchase_cost"] if advice is not None else None
    st.caption(f"Latest supplied cash: {money(summary['latest_cash_balance'])} as of {summary['latest_cash_balance_date']}. Advisory purchase cost: {money(cost)}. Enter any proposed cost below; it does not authorize a purchase.")
    proposed = st.number_input(f"Assumed immediate payment ({workspace['currency']})", min_value=0.0, value=float(cost or 0), step=10.0, key=f"{prefix}_purchase_cost")
    result = purchase_scenario(summary["latest_cash_balance"], proposed)
    st.metric("Cash after assumed payment", money(result["cash_after_purchase"]))
    st.caption("Assumes unchanged starting cash and full immediate payment. Unreported obligations, intervening cash flows and credit terms are excluded. This is not an available-to-spend or solvency assessment.")
