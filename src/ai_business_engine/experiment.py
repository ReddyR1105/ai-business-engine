"""Run the first one-day-ahead forecasting experiment from a local checkout."""

from pathlib import Path

import pandas as pd

from ai_business_engine.evaluation.metrics import evaluate
from ai_business_engine.features.time_series import add_time_series_features
from ai_business_engine.ingestion.sales import load_sales
from ai_business_engine.ingestion.synthetic import generate_sample_sales
from ai_business_engine.models.baselines.moving_average import predict


def split_by_time(
    sales: pd.DataFrame, test_days: int = 30
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reserve the final calendar days for testing, across all products."""
    if sales.empty or test_days < 1:
        raise ValueError("Provide nonempty sales and a positive number of test days.")
    cutoff = sales["date"].max() - pd.Timedelta(days=test_days - 1)
    train = sales.loc[sales["date"] < cutoff].copy()
    test = sales.loc[sales["date"] >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("The time split must leave both history and test data.")
    return train, test


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    sample_path = project_root / "data" / "raw" / "sample_sales.csv"
    if not sample_path.exists():
        generate_sample_sales(sample_path)
    sales = load_sales(sample_path)
    features = add_time_series_features(sales)
    # Warm-up rows have insufficient history. Never fill them with future sales.
    features = features.dropna(subset=["sales_lag_1", "sales_lag_7", "rolling_mean_7"])
    train, test = split_by_time(features)

    # This baseline has no parameters to fit. The time split still defines an
    # unseen evaluation period for comparison with trained models later.
    # Walk-forward evaluation assumes yesterday's actual sales are available
    # before forecasting today, including as we progress through the test period.
    # It does NOT forecast all 30 days at once from a fixed starting date.
    test["predicted_units_sold"] = predict(test)
    print(f"Dataset: {sample_path} ({len(sales)} rows)")
    print(f"History: {train['date'].min().date()} to {train['date'].max().date()}")
    print(f"Test: {test['date'].min().date()} to {test['date'].max().date()} ({len(test)} rows)")
    print("Evaluation: one-day-ahead, updated daily with observed sales")
    print("First seven days per product excluded as feature warm-up.")
    for name, frame in [("Overall", test), *list(test.groupby("product_id"))]:
        metrics = evaluate(frame["units_sold"], frame["predicted_units_sold"])
        print(
            f"{name}: MAE={metrics['MAE']:.2f} units, "
            f"RMSE={metrics['RMSE']:.2f} units, WAPE={metrics['WAPE']:.2f}%"
        )


if __name__ == "__main__":
    main()
