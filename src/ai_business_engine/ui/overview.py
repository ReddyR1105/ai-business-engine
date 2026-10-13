"""Combined view, sourced entirely from reusable calculations."""

import streamlit as st

from ai_business_engine.finance.metrics import summarize_finances
from ai_business_engine.ui.advisor import report
from ai_business_engine.ui.common import finance_cards


def render(workspace: dict) -> None:
    st.title("Business Overview")
    st.write("Understand your business. Predict what's next. Know what to consider.")
    if "finance" in workspace:
        frame = workspace["finance"]
        st.caption(f"Finance: {frame.date.min().date()} to {frame.date.max().date()}")
        finance_cards(summarize_finances(frame), workspace["currency"])
    else:
        st.info("Upload finance data to see financial metrics.")
    left, right = st.columns(2)
    with left:
        st.subheader("Recent sales")
        if "sales" in workspace:
            trend = workspace["sales"].groupby("date").units_sold.sum().tail(60)
            st.line_chart(trend.rename("Units sold"))
        else:
            st.info("Sales data not supplied.")
    with right:
        st.subheader("Next-day forecast")
        if "forecasts" in workspace:
            forecasts = workspace["forecasts"]
            st.caption(f"{forecasts.date.iloc[0].date()} • {workspace['model']} • units sold")
            st.dataframe(forecasts[["product_id", workspace["model"]]], hide_index=True)
        else:
            st.info("Open Sales → Train and evaluate → Generate next-day forecasts. Models run only when requested.")
    st.subheader("Management attention")
    health = report(workspace)
    st.write(health["summary"])
    if health["alerts"]:
        st.dataframe(health["alerts"][:4], hide_index=True)
    st.caption("Advisory observations from supplied data; open AI CFO for evidence, coverage limitations and adjustable scenarios.")
