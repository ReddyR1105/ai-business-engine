"""Financial presentation with flow totals and dated balance snapshots."""

import streamlit as st

from ai_business_engine.finance.metrics import summarize_finances
from ai_business_engine.finance.trends import daily_trends, monthly_trends
from ai_business_engine.ui.common import finance_cards, money, table_download


def render(workspace: dict) -> None:
    st.title("Finance")
    frame = workspace.get("finance")
    if frame is None:
        st.info("Upload finance in Data Upload, or select Demonstration.")
        return
    st.caption(f"Reported period: {frame.date.min().date()} to {frame.date.max().date()} • {len(frame):,} daily records")
    summary = summarize_finances(frame)
    finance_cards(summary, workspace["currency"])
    st.caption("Revenue minus supplied expenses is operating surplus, not audited net profit. Zero-revenue margins are undefined and omitted from average daily margins.")
    st.write(f"Average daily profit margin (defined rows only): {money(summary['average_profit_margin'])}%")
    if "latest_inventory_value" in summary:
        st.write(f"Latest reported inventory value: {money(summary['latest_inventory_value'])} (snapshot {summary['latest_inventory_value_date']})")
    monthly = monthly_trends(frame)
    st.subheader("Monthly flows")
    st.line_chart(monthly.set_index("month")[["revenue", "expenses", "profit"]].rename(columns={"profit": "operating_surplus"}))
    st.caption("Monthly sums cover reported days only; absent dates are not silently filled with zero.")
    st.subheader("Cash snapshots")
    st.line_chart(frame.set_index("date")[["cash_balance"]])
    st.dataframe(monthly.rename(columns={"profit": "operating_surplus", "profit_margin": "operating_margin"}), hide_index=True)
    table_download(daily_trends(frame), "Download calculated daily finance", "finance_calculations.csv")
