"""Read manually supplied M5 files and select a small training-only subset."""

from pathlib import Path

import pandas as pd


STORE_ID = "CA_1"
PRODUCT_COUNT = 20
TRAIN_END_DAY = 1885
VALIDATION_END_DAY = 1913
TEST_END_DAY = 1941
METADATA = ["item_id", "store_id", "dept_id", "cat_id", "state_id"]
DAY_COLUMNS = [f"d_{day}" for day in range(1, TEST_END_DAY + 1)]


def validate_calendar(calendar: pd.DataFrame) -> pd.DataFrame:
    """Verify all benchmark day/date mappings, not just the split endpoints."""
    required = ["d", "date", "wm_yr_wk"]
    if not set(required).issubset(calendar.columns):
        raise ValueError("calendar.csv needs d, date, and wm_yr_wk columns.")
    # The official calendar includes dates beyond the observed sales. Those
    # future dates are unnecessary for our historical benchmark.
    calendar = calendar.loc[calendar["d"].isin(DAY_COLUMNS), required].copy()
    if calendar.isna().any().any() or calendar["d"].duplicated().any():
        raise ValueError("Calendar keys and values must be complete and unique.")
    if set(calendar["d"]) != set(DAY_COLUMNS):
        raise ValueError("Calendar must contain every day from d_1 through d_1941.")
    calendar["day_number"] = calendar["d"].str.removeprefix("d_").astype(int)
    calendar["date"] = pd.to_datetime(calendar["date"], format="%Y-%m-%d", errors="raise")
    calendar = calendar.sort_values("day_number").reset_index(drop=True)
    expected = pd.Series(pd.date_range("2011-01-29", periods=TEST_END_DAY))
    if not calendar["date"].eq(expected).all():
        raise ValueError("M5 day/date mapping must start at 2011-01-29 and advance daily.")

    # M5 retail weeks start on Saturday. Check the mapping so prices cannot
    # accidentally be assigned to a different or nonconsecutive calendar week.
    week_start = calendar["date"] - pd.to_timedelta((calendar["date"].dt.dayofweek + 2) % 7, unit="D")
    pairs = calendar.assign(week_start=week_start)[["wm_yr_wk", "week_start"]].drop_duplicates()
    if pairs["wm_yr_wk"].duplicated().any() or pairs["week_start"].duplicated().any():
        raise ValueError("Each M5 week identifier must map to exactly one Saturday-start week.")
    return calendar


def select_products(sales: pd.DataFrame) -> pd.DataFrame:
    """Select exactly 20 CA_1 items by training sales, with item-ID tie breaking."""
    candidates = sales.loc[sales["store_id"] == STORE_ID].copy()
    if candidates[METADATA].isna().any().any():
        raise ValueError("M5 product/store metadata must not be missing.")
    if candidates.duplicated(["item_id", "store_id"]).any():
        raise ValueError("M5 sales must have one row per item and store.")

    # Only these columns participate in selection. Even enormous future sales
    # must not change the chosen products. Do not select by full-history totals.
    training = candidates[[f"d_{day}" for day in range(1, TRAIN_END_DAY + 1)]]
    training = training.apply(pd.to_numeric, errors="raise")
    if training.isna().any().any() or training.isin([float("inf"), -float("inf")]).any().any():
        raise ValueError("Training sales must be finite and complete.")
    if (training < 0).any().any():
        raise ValueError("Training sales must be nonnegative.")
    candidates["training_total"] = training.sum(axis=1)
    candidates = candidates.loc[candidates["training_total"] > 0]
    ranked = candidates.sort_values(["training_total", "item_id"], ascending=[False, True])
    if len(ranked) < PRODUCT_COUNT:
        raise ValueError("Need at least 20 CA_1 products with positive training-period sales.")
    return ranked.head(PRODUCT_COUNT).drop(columns="training_total").copy()


def load_m5(directory: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return selected daily sales, selected weekly prices, and verified calendar.

    This function only reads local files. It never downloads data, creates sample
    M5 data, or overwrites the source CSVs. Cleaning supplies historical prices.
    """
    directory = Path(directory)
    filenames = ["sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv"]
    missing = [name for name in filenames if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Place the required M5 files in {directory}. Missing: {', '.join(missing)}")
    calendar = validate_calendar(pd.read_csv(directory / "calendar.csv"))

    # Read sales in chunks and retain only CA_1 before reshaping. Expanding every
    # store and product at once would create tens of millions of daily rows.
    store_chunks = []
    for chunk in pd.read_csv(
        directory / "sales_train_evaluation.csv", usecols=METADATA + DAY_COLUMNS,
        dtype={column: "string" for column in METADATA}, chunksize=512,
    ):
        store_chunks.append(chunk.loc[chunk["store_id"] == STORE_ID])
    wide = select_products(pd.concat(store_chunks, ignore_index=True))
    daily = wide.melt(
        id_vars=METADATA, value_vars=DAY_COLUMNS, var_name="d", value_name="units_sold"
    )
    daily = daily.merge(calendar, on="d", how="left", validate="many_to_one")
    # An item at another store is a separate series. Keep the original IDs as
    # metadata, while using the combined ID with our existing feature functions.
    daily["product_id"] = daily["store_id"] + "::" + daily["item_id"]

    price_chunks = []
    for chunk in pd.read_csv(
        directory / "sell_prices.csv",
        usecols=["store_id", "item_id", "wm_yr_wk", "sell_price"],
        dtype={"store_id": "string", "item_id": "string"}, chunksize=100_000,
    ):
        matches = (chunk["store_id"] == STORE_ID) & chunk["item_id"].isin(wide["item_id"])
        price_chunks.append(chunk.loc[matches])
    prices = pd.concat(price_chunks, ignore_index=True)
    return daily.sort_values(["product_id", "date"]).reset_index(drop=True), prices, calendar
