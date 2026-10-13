"""Dated stock assumptions and advisory one-day shortfalls."""

import pandas as pd
import streamlit as st

from ai_business_engine.inventory.metrics import purchase_summary
from ai_business_engine.ui.common import current_advice, money, table_download


def render(workspace: dict) -> None:
    st.title("Inventory")
    if "inventory" not in workspace:
        st.info("Upload inventory in Data Upload, or select Demonstration.")
        return
    st.dataframe(workspace["inventory"], hide_index=True)
    st.caption("All quantities are product units. Unit costs use the workspace currency. One-day advice does not account for supplier lead times or demand uncertainty.")
    if "forecasts" not in workspace:
        st.info("In Sales, train/evaluate and generate next-day forecasts first.")
        return
    expected = (workspace["forecasts"].date.iloc[0] - pd.Timedelta(days=1)).date()
    prefix = ("demo" if workspace["demo"] else "business") + f"_{workspace['revisions'].get('inventory', 0)}_{workspace['revisions'].get('sales', 0)}"
    workspace["stock_date"] = st.date_input("Stock snapshot date (end of day)", value=workspace.get("stock_date"), key=f"{prefix}_stock_date")
    workspace["stock_confirmed"] = st.checkbox(
        "Stock is an end-of-day snapshot and incoming stock will be available before forecast-day sales",
        value=workspace["stock_confirmed"], key=f"{prefix}_stock_confirm")
    workspace["zero_buffers"] = st.checkbox(
        "Explicit assumption: treat missing safety stock and incoming stock as zero",
        value=workspace["zero_buffers"], key=f"{prefix}_zero_buffers")
    if workspace["stock_date"] != expected:
        st.warning(f"Supply a stock snapshot for {expected}. Stale stock is not silently projected forward.")
    advice = current_advice(workspace)
    if advice is None:
        st.info("Confirm the stock date and timing above before calculating advice.")
        return
    st.write(f"Selected forecast model: **{workspace['model']}**. Shortfall = max(0, next-day forecast + safety stock − current stock − incoming stock).")
    st.dataframe(advice, hide_index=True)
    summary = purchase_summary(advice)
    st.metric("Products with advisory shortfall", summary["products_with_shortfall"])
    st.metric(f"Estimated purchase cost ({workspace['currency']})", money(summary["total_purchase_cost"]))
    if summary["total_purchase_cost"] is None:
        st.warning(f"Incomplete inputs: {summary['incomplete_products']} products. Known cost subtotal: {summary['known_cost_subtotal']:,.2f}; this is not a complete purchasing budget.")
    st.caption("Fractional forecasts/shortfalls are expected values, not order pack sizes. No purchases are placed. Unmatched IDs and missing costs remain visible.")
    table_download(advice, "Download advisory table", "inventory_advice.csv")
