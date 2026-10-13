"""Preserve daily sales and attach only prices from already completed weeks."""

from math import isfinite

import pandas as pd

from ai_business_engine.ingestion.m5 import PRODUCT_COUNT, STORE_ID, TEST_END_DAY


def clean_m5_sales(
    sales: pd.DataFrame, prices: pd.DataFrame, calendar: pd.DataFrame
) -> pd.DataFrame:
    """Return continuous daily rows, with unknown leading prices left missing.

    Sales are never filled or filtered based on their value. Zero is a real
    observation. Missing observations cause an error instead of becoming zeros.
    """
    sales = sales.sort_values(["product_id", "date"]).copy()
    required = ["product_id", "item_id", "store_id", "date", "day_number", "units_sold"]
    if sales.empty or sales[required].isna().any().any():
        raise ValueError("M5 sales and keys must be nonempty and complete.")
    if not sales["store_id"].eq(STORE_ID).all() or sales["product_id"].nunique() != PRODUCT_COUNT:
        raise ValueError("This benchmark requires exactly 20 products from CA_1.")
    if sales.duplicated(["store_id", "item_id", "date"]).any():
        raise ValueError("Duplicate item/store/date observations are not allowed.")
    sales["units_sold"] = pd.to_numeric(sales["units_sold"], errors="raise")
    if not sales["units_sold"].map(isfinite).all() or (sales["units_sold"] < 0).any():
        raise ValueError("Sales must be finite and nonnegative.")
    for _, group in sales.groupby("product_id"):
        # Require the entire historical grid BEFORE calculating lags. Dropping
        # internal rows would turn a seven-row lag into something other than 7 days.
        if group["day_number"].tolist() != list(range(1, TEST_END_DAY + 1)):
            raise ValueError("Each selected product needs every day d_1 through d_1941.")
        if not group["date"].reset_index(drop=True).equals(calendar["date"].reset_index(drop=True)):
            raise ValueError("Sales dates must match the verified M5 calendar.")
        if group[["store_id", "item_id"]].drop_duplicates().shape[0] != 1:
            raise ValueError("A product ID must identify exactly one item/store pair.")

    prices = prices.copy()
    price_keys = ["store_id", "item_id", "wm_yr_wk"]
    if prices[price_keys].isna().any().any():
        raise ValueError("Price records must not have missing item/store/week keys.")
    if prices.duplicated(price_keys).any():
        raise ValueError("Weekly prices must be unique per item, store, and week.")
    prices["sell_price"] = pd.to_numeric(prices["sell_price"], errors="raise")
    # A missing reported price provides no new information. Ignore that price
    # record (not its sales rows), so the as-of lookup can use an older known
    # price if one exists. Without one, price stays missing until after lagging.
    prices = prices.dropna(subset=["sell_price"]).copy()
    if not prices["sell_price"].map(isfinite).all() or (prices["sell_price"] <= 0).any():
        raise ValueError("Reported prices must be finite and positive.")

    # A week's reported price is available only AFTER that full week ends.
    # Add seven days to its Saturday start, rather than using the last date
    # present in the file: the final observed week may be only partially present.
    weeks = calendar.groupby("wm_yr_wk", as_index=False)["date"].min()
    weeks["price_available_from"] = weeks["date"] + pd.Timedelta(days=7)
    prices = prices.merge(
        weeks[["wm_yr_wk", "price_available_from"]], on="wm_yr_wk", how="inner", validate="many_to_one"
    ).rename(columns={"wm_yr_wk": "price_week", "sell_price": "price"})

    pieces = []
    for _, group in sales.groupby("product_id", sort=True):
        item = group["item_id"].iloc[0]
        store = group["store_id"].iloc[0]
        history = prices.loc[(prices["item_id"] == item) & (prices["store_id"] == store)]
        history = history[["price_available_from", "price_week", "price"]].sort_values("price_available_from")
        # Backward as-of lookup means "latest record available by this date".
        # It carries older prices forward across missing weeks, never backward
        # from the future. Leading unknowns stay NaN, and every sales row stays.
        joined = pd.merge_asof(
            group.sort_values("date"), history,
            left_on="date", right_on="price_available_from", direction="backward",
        )
        pieces.append(joined)
    return pd.concat(pieces, ignore_index=True)
