"""CSV guidance, session uploads, and downloadable demonstration templates."""

import pandas as pd
import streamlit as st

from ai_business_engine.ui.common import DEMO, ROOT, accept_upload, clear_results

SCHEMAS = {
    "sales": "date,product_id,units_sold,price,promotion",
    "finance": "date,revenue,expenses,cash_balance (optional: inventory_value)",
    "inventory": "product_id,current_stock (optional: unit_cost,safety_stock,incoming_stock)",
    "future_inputs": "date,product_id,price,promotion",
}


def render(workspace: dict) -> None:
    st.title("Data Upload")
    st.write("Use one business and one currency per workspace. Dates use YYYY-MM-DD; IDs must match exactly across files.")
    st.caption("Sales: one row per product/day, including real zero-sale days. Do not fill unknown days with invented zeros. Finance: one row per reported day. Inventory: one row per product.")
    if not workspace["demo"]:
        workspace["currency"] = st.text_input("Currency label (no conversion is performed)", workspace["currency"], key="business_currency")
        workspace["context_confirmed"] = st.checkbox(
            "I confirm these files describe the same business and currency", value=workspace["context_confirmed"], key="business_context")
    else:
        st.info("Demo data is bundled and synthetic. Select My business in the sidebar to upload your own files.")
    for kind, schema in SCHEMAS.items():
        with st.expander(kind.replace("_", " ").title(), expanded=not workspace["demo"]):
            st.code(schema, language=None)
            if not workspace["demo"]:
                slot = workspace["upload_slots"].get(kind, 0)
                upload = st.file_uploader(f"Upload {kind.replace('_', ' ')} CSV (up to 10 MB)", type=["csv"], key=f"upload_{kind}_{slot}")
                if upload is not None:
                    accept_upload(workspace, kind, upload.getvalue())
                if kind in workspace["fingerprints"] and st.button(f"Remove loaded {kind}", key=f"remove_{kind}"):
                    workspace.pop(kind, None)
                    workspace["fingerprints"].pop(kind, None)
                    workspace["errors"].pop(kind, None)
                    clear_results(workspace, kind)
                    workspace["upload_slots"][kind] = slot + 1
                    st.rerun()
            if kind in workspace["errors"]:
                st.error(workspace["errors"][kind])
            if kind in workspace:
                frame = workspace[kind]
                st.caption(f"{len(frame):,} rows loaded")
                st.dataframe(frame.head(8), hide_index=True)
            st.download_button(f"Download synthetic {kind} example", (DEMO / f"{kind}.csv").read_bytes(),
                               f"example_{kind}.csv", "text/csv", key=f"template_{kind}")
    st.caption("Missing optional inventory values remain unknown until you explicitly assume zero. Cash may be negative; revenue and expenses may not. Future-input prices and promotions must be planned/known for the next date, not copied silently.")
    st.caption("Accepted data persists while navigating. Use Remove loaded data to discard a file; clearing the file chooser alone does not discard accepted data.")
    with st.expander("Optional M5 benchmark"):
        required = ["sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv"]
        st.write("M5 is not required to launch the app. The CA_1 / 20-product benchmark remains a separate command.")
        for filename in required:
            st.write(f"{filename}: {'present' if (ROOT / 'data/raw/m5' / filename).exists() else 'not present'}")
        st.code("python -m ai_business_engine.m5_experiment", language="powershell")
