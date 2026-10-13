"""One-day stock advice. No orders, supplier planning, or transactions."""

import pandas as pd


def inventory_advice(
    inventory: pd.DataFrame, forecasts: pd.DataFrame, *, assume_zero_buffers: bool = False
) -> pd.DataFrame:
    """Join stock to next-day predictions; keep unmatched products visible.

    Caller confirms that current_stock is available before forecast date and
    incoming_stock arrives by that date. Raw negative forecasts are flagged,
    not silently clipped or substituted with another model's predictions.
    """
    if forecasts.empty or forecasts["product_id"].duplicated().any():
        raise ValueError("Provide one next-day forecast per product.")
    if forecasts["date"].isna().any() or forecasts["date"].nunique() != 1:
        raise ValueError("Inventory advice requires one shared forecast date.")
    required = ["product_id", "date", "predicted_units_sold"]
    result = inventory.merge(forecasts[required], on="product_id", how="outer", validate="one_to_one", indicator=True)
    result["assumptions"] = "Provided stock inputs"
    if assume_zero_buffers:
        assumed = result[["safety_stock", "incoming_stock"]].isna().any(axis=1)
        result[["safety_stock", "incoming_stock"]] = result[["safety_stock", "incoming_stock"]].fillna(0)
        result.loc[assumed, "assumptions"] = "Missing safety/incoming stock explicitly assumed zero"
    result["status"] = "Ready"
    result.loc[result["_merge"] == "left_only", "status"] = "No matching forecast"
    result.loc[result["_merge"] == "right_only", "status"] = "No matching inventory"
    matched = result["_merge"] == "both"
    missing = result[["safety_stock", "incoming_stock"]].isna().any(axis=1)
    result.loc[matched & missing, "status"] = "Supply safety/incoming stock or confirm zero assumption"
    forecast = result["predicted_units_sold"]
    invalid = forecast.isna() | forecast.isin([float("inf"), -float("inf")]) | (forecast < 0)
    result.loc[matched & invalid, "status"] = "Invalid/negative forecast; choose a usable model"
    ready = result["status"].eq("Ready")
    available = result["current_stock"] + result["incoming_stock"]
    result["estimated_next_day_shortage"] = (forecast - available).clip(lower=0).where(ready)
    result["advisory_shortfall"] = (forecast + result["safety_stock"] - available).clip(lower=0).where(ready)
    result["estimated_purchase_cost"] = result["advisory_shortfall"] * result["unit_cost"]
    result.loc[result["advisory_shortfall"].eq(0), "estimated_purchase_cost"] = 0.0
    return result.drop(columns="_merge").sort_values("product_id").reset_index(drop=True)


def purchase_summary(advice: pd.DataFrame) -> dict:
    """Avoid presenting a partial known cost as the complete purchase budget."""
    complete = not advice.empty and advice["status"].eq("Ready").all() and advice["estimated_purchase_cost"].notna().all()
    return {
        "known_cost_subtotal": float(advice["estimated_purchase_cost"].sum()),
        "total_purchase_cost": float(advice["estimated_purchase_cost"].sum()) if complete else None,
        "products_with_shortfall": int(advice["advisory_shortfall"].gt(0).sum()),
        "incomplete_products": int((~advice["status"].eq("Ready") | advice["estimated_purchase_cost"].isna()).sum()),
    }
