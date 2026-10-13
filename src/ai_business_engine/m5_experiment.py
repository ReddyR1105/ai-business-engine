"""Run a local, one-day-ahead M5 comparison after the data is supplied manually."""

from math import isfinite
from pathlib import Path

import pandas as pd
import torch

from ai_business_engine.cleaning.m5 import clean_m5_sales
from ai_business_engine.evaluation.metrics import evaluate
from ai_business_engine.features.neural import NeuralPreprocessor
from ai_business_engine.features.time_series import add_time_series_features
from ai_business_engine.ingestion.m5 import (
    PRODUCT_COUNT, TRAIN_END_DAY, VALIDATION_END_DAY, TEST_END_DAY, load_m5,
)
from ai_business_engine.models.baselines.moving_average import predict as predict_baseline
from ai_business_engine.models.neural.mlp import predict as predict_neural
from ai_business_engine.training.train_mlp import TrainingResult, train_mlp


def prepare_m5_splits(sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build causal features on the complete daily grid, then use fixed M5 periods."""
    features = add_time_series_features(sales)
    # Cleaning left all dates in place. Only AFTER calculating lags, remove rows
    # with missing price or incomplete historical features, in any partition.
    # Their observed sales still inform later lags. Never fill a price here, and
    # never filter based on sales being zero. Both models use this same subset.
    features = features.dropna(subset=["sales_lag_1", "sales_lag_7", "rolling_mean_7", "price"])
    features = features.sort_values(["date", "product_id"])
    periods = [(1, TRAIN_END_DAY), (TRAIN_END_DAY + 1, VALIDATION_END_DAY),
               (VALIDATION_END_DAY + 1, TEST_END_DAY)]
    partitions = []
    for start, end in periods:
        frame = features.loc[features["day_number"].between(start, end)].copy()
        if frame.empty:
            raise ValueError("Each M5 partition needs usable rows after price/feature filtering.")
        if start == 1 and frame["product_id"].nunique() != PRODUCT_COUNT:
            raise ValueError("All 20 selected products need usable training rows; no replacements are selected.")
        # Validation/test may contain fewer rows or products after filtering.
        # Keep the selected set fixed; report coverage rather than filling prices
        # or replacing a product based on held-out information.
        partitions.append(frame)
    return tuple(partitions)


def relative_wape_improvement(baseline_wape: float, neural_wape: float) -> float:
    """Percentage error reduction; negative means worse, NaN means undefined."""
    # A perfect baseline (WAPE=0) has no positive error from which to calculate
    # a percentage reduction. Zero total actual sales also makes WAPE undefined.
    if not isfinite(baseline_wape) or not isfinite(neural_wape) or baseline_wape <= 0:
        return float("nan")
    return 100 * (baseline_wape - neural_wape) / baseline_wape


def compare_models(
    train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame
) -> tuple[TrainingResult, pd.DataFrame, pd.DataFrame]:
    """Fit on training, select by validation, then score both models on the same rows."""
    # Check the caller's partitions too: swapping test and validation must not
    # accidentally use the final holdout for early stopping.
    for frame, start, end in [
        (train, 1, TRAIN_END_DAY),
        (validation, TRAIN_END_DAY + 1, VALIDATION_END_DAY),
        (test, VALIDATION_END_DAY + 1, TEST_END_DAY),
    ]:
        if frame.empty or not frame["day_number"].between(start, end).all():
            raise ValueError("Comparison inputs must respect the fixed M5 day boundaries.")

    # M5 has no synthetic promotion flag. Disabling it removes the input column
    # rather than inventing promotion observations. The model width adapts to X.
    preprocessor = NeuralPreprocessor(include_promotion=False).fit(train)
    train_inputs = preprocessor.transform(train)
    validation_inputs = preprocessor.transform(validation)
    train_targets = torch.tensor(train["units_sold"].tolist(), dtype=torch.float32).unsqueeze(1)
    validation_targets = torch.tensor(validation["units_sold"].tolist(), dtype=torch.float32).unsqueeze(1)
    result = train_mlp(train_inputs, train_targets, validation_inputs, validation_targets)

    # Only after training and validation-based weight selection do we transform
    # and predict the test rows. Actual test sales never enter train_mlp.
    test_inputs = preprocessor.transform(test)
    comparison = test.copy()
    comparison["moving_average"] = predict_baseline(test)
    comparison["mlp"] = predict_neural(result.model, test_inputs).tolist()
    records = []
    for product, frame in [("Overall", comparison), *list(comparison.groupby("product_id"))]:
        baseline = evaluate(frame["units_sold"], frame["moving_average"])
        neural = evaluate(frame["units_sold"], frame["mlp"])
        improvement = relative_wape_improvement(baseline["WAPE"], neural["WAPE"])
        for name, scores in [("moving_average", baseline), ("mlp", neural)]:
            records.append({
                "product": product, "model": name, **scores,
                "relative_WAPE_improvement_pct": improvement if name == "mlp" else float("nan"),
            })
    return result, comparison, pd.DataFrame(records)


def main() -> None:
    directory = Path(__file__).resolve().parents[2] / "data" / "raw" / "m5"
    sales, prices, calendar = load_m5(directory)
    # Display exactly the IDs used for grouping/encoding, even if later data
    # validation stops the run. This order is alphabetical, not selection rank.
    selected_ids = sorted(sales["product_id"].unique())
    print(f"Selected product IDs ({len(selected_ids)}; sorted by ID; selected using training sales only):")
    for product_id in selected_ids:
        print(f"  {product_id}")
    cleaned = clean_m5_sales(sales, prices, calendar)
    train, validation, test = prepare_m5_splits(cleaned)
    print(f"Store: CA_1; products: {sales['product_id'].nunique()}; raw daily rows: {len(sales)}")
    print(f"Calendar verified: d_1 through d_{TEST_END_DAY}.")
    for name, frame, start, end in [
        ("Training", train, 1, TRAIN_END_DAY),
        ("Validation", validation, TRAIN_END_DAY + 1, VALIDATION_END_DAY),
        ("Test", test, VALIDATION_END_DAY + 1, TEST_END_DAY),
    ]:
        period = calendar.loc[calendar["day_number"].between(start, end), "date"]
        original = cleaned.loc[cleaned["day_number"].between(start, end)]
        print(f"{name} period: {period.min().date()} to {period.max().date()} (d_{start}-d_{end})")
        print(f"  Usable dates: {frame['date'].min().date()} to {frame['date'].max().date()}; rows: {len(frame)}")
        print(f"  Retained products: {frame['product_id'].nunique()}/{PRODUCT_COUNT}; "
              f"excluded rows: {len(original) - len(frame)}; rows with unavailable price: {original['price'].isna().sum()}")
    print(f"Usable rows: {len(train) + len(validation) + len(test)}; missing price/incomplete feature rows excluded: "
          f"{len(sales) - len(train) - len(validation) - len(test)}")
    result, _, report = compare_models(train, validation, test)
    print(f"Best neural-network epoch: {result.best_epoch}; epochs run: {len(result.history)}")
    print("One-day-ahead forecasts with daily observed sales updates; model weights stay fixed.")
    print("Price input: latest reported price from a completed week; promotion omitted.")
    print("MAE/RMSE: units; WAPE: percent; relative improvement: percent error reduction (negative=worse).")
    print("NaN means undefined/not applicable. This is not an official M5 leaderboard score.")
    print(report.to_string(index=False, float_format=lambda value: f"{value:.2f}"))


if __name__ == "__main__":
    main()
