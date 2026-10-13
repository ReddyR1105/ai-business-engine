"""Session data and display helpers shared by the six dashboard sections."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from ai_business_engine.ingestion.finance import load_finance
from ai_business_engine.ingestion.inventory import load_inventory
from ai_business_engine.ingestion.sales import load_sales
from ai_business_engine.forecasting.next_day import next_day_features
from ai_business_engine.inventory.metrics import inventory_advice

ROOT = Path(__file__).resolve().parents[3]
DEMO = ROOT / "data" / "demo"
LOADERS = {"sales": load_sales, "finance": load_finance, "inventory": load_inventory}


def new_workspace(demo: bool = False) -> dict:
    # Each source has its own frames AND trained results. Switching sources can
    # never fill an absent business file with a demonstration file.
    workspace = {"demo": demo, "currency": "USD" if demo else "Currency units",
                 "context_confirmed": demo, "stock_confirmed": demo,
                 "zero_buffers": False, "stock_date": pd.Timestamp("2025-12-31").date() if demo else None,
                 "fingerprints": {}, "errors": {}, "revisions": {}, "upload_slots": {}, "runs": 0}
    if demo:
        for kind, loader in LOADERS.items():
            workspace[kind] = loader(DEMO / f"{kind}.csv")
        workspace["future_inputs"] = pd.read_csv(DEMO / "future_inputs.csv", dtype={"product_id": "string"})
    return workspace


def clear_results(workspace: dict, kind: str) -> None:
    if kind == "sales":
        for name in ("experiment", "forecasts", "model", "future_inputs"):
            workspace.pop(name, None)
        workspace["fingerprints"].pop("future_inputs", None)
        workspace["errors"].pop("future_inputs", None)
        workspace["stock_confirmed"] = False
    if kind == "future_inputs":
        workspace.pop("forecasts", None)
    if kind == "inventory":
        workspace["stock_confirmed"] = False


def accept_upload(workspace: dict, kind: str, content: bytes) -> None:
    """Replace only this source's data; invalidate results even on bad uploads."""
    fingerprint = sha256(content).hexdigest()
    if workspace["fingerprints"].get(kind) == fingerprint:
        return
    workspace["fingerprints"][kind] = fingerprint
    workspace["revisions"][kind] = workspace["revisions"].get(kind, 0) + 1
    workspace.pop(kind, None)
    workspace["errors"].pop(kind, None)
    clear_results(workspace, kind)
    try:
        if len(content) > 10_000_000:
            raise ValueError("The local MVP accepts CSVs up to 10 MB. Use a smaller product/date subset.")
        if kind == "future_inputs":
            if "sales" not in workspace:
                raise ValueError("Load valid historical sales before future inputs.")
            frame = pd.read_csv(BytesIO(content), dtype={"product_id": "string"})
            next_day_features(workspace["sales"], frame)
        else:
            frame = LOADERS[kind](BytesIO(content))
        workspace[kind] = frame
    except (ValueError, TypeError, UnicodeError, pd.errors.ParserError) as exc:
        workspace["errors"][kind] = str(exc)


def current_advice(workspace: dict) -> pd.DataFrame | None:
    if not all(name in workspace for name in ("inventory", "forecasts", "model")):
        return None
    if not workspace["stock_confirmed"]:
        return None
    forecasts = workspace["forecasts"]
    stock_date = workspace.get("stock_date")
    if stock_date is None or pd.Timestamp(stock_date) != forecasts["date"].iloc[0] - pd.Timedelta(days=1):
        return None
    selected = forecasts[["date", "product_id", workspace["model"]]].rename(
        columns={workspace["model"]: "predicted_units_sold"})
    return inventory_advice(workspace["inventory"], selected, assume_zero_buffers=workspace["zero_buffers"])


def money(value) -> str:
    return "Unavailable" if value is None or pd.isna(value) else f"{value:,.2f}"


def table_download(frame: pd.DataFrame, label: str, filename: str) -> None:
    st.download_button(label, frame.to_csv(index=False).encode("utf-8"), filename, "text/csv")


def finance_cards(summary: dict, currency: str) -> None:
    st.caption(f"Amounts in {currency}. Operating surplus uses only the expenses supplied.")
    columns = st.columns(3)
    for column, label, key in zip(columns, ["Revenue", "Expenses", "Operating surplus"],
                                   ["total_revenue", "total_expenses", "total_profit"]):
        column.metric(label, money(summary[key]))
    columns = st.columns(2)
    margin = summary["operating_margin"]
    columns[0].metric("Operating margin", "Undefined" if margin is None else f"{margin:.1f}%")
    columns[1].metric("Latest cash balance", money(summary["latest_cash_balance"]))
    st.caption(f"Cash snapshot: {summary['latest_cash_balance_date']}. Balances are never summed.")
