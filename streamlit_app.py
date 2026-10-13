"""Local dashboard entry point. Run with: python -m streamlit run streamlit_app.py."""

import streamlit as st

from ai_business_engine.ui import advisor, data, finance, inventory, overview, sales
from ai_business_engine.ui.common import new_workspace

st.set_page_config(page_title="Business Decision Engine", page_icon="📊", layout="wide")
st.sidebar.title("Business Decision Engine")
st.sidebar.caption("Understand your business. Predict what's next. Know what to consider.")
source = st.sidebar.radio("Data source", ["Demonstration", "My business"], key="source")
if "workspaces" not in st.session_state:
    st.session_state.workspaces = {}
if source not in st.session_state.workspaces:
    st.session_state.workspaces[source] = new_workspace(demo=source == "Demonstration")
workspace = st.session_state.workspaces[source]
page = st.sidebar.radio("Section", ["Overview", "Sales", "Inventory", "Finance", "AI CFO", "Data Upload"], key="page")
st.sidebar.caption("Local, read-only advice. No transactions, external accounts, or conversational AI.")
if workspace["demo"]:
    st.warning("DEMONSTRATION • All figures are synthetic. Stock snapshot: 2025-12-31; forecast inputs: 2026-01-01.")
else:
    st.info("MY BUSINESS • Uploaded files stay separate from demo data, in this session's memory. No automatic disk saves.")
pages = {"Overview": overview.render, "Sales": sales.render, "Inventory": inventory.render,
         "Finance": finance.render, "AI CFO": advisor.render, "Data Upload": data.render}
pages[page](workspace)
