"""Compare a small neural network and the existing baseline on identical test rows."""

from pathlib import Path

import pandas as pd
import torch

from ai_business_engine.evaluation.metrics import evaluate
from ai_business_engine.features.neural import NeuralPreprocessor
from ai_business_engine.features.time_series import add_time_series_features
from ai_business_engine.ingestion.sales import load_sales
from ai_business_engine.ingestion.synthetic import generate_sample_sales
from ai_business_engine.models.baselines.moving_average import predict as predict_baseline
from ai_business_engine.models.neural.mlp import predict as predict_neural
from ai_business_engine.training.splits import chronological_split
from ai_business_engine.training.train_mlp import train_mlp


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    sample_path = project_root / "data" / "raw" / "sample_sales.csv"
    if not sample_path.exists():
        generate_sample_sales(sample_path)
    sales = load_sales(sample_path)

    # Reuse the baseline's backward-looking features unchanged. Calculating them
    # before splitting is valid for daily updated one-day-ahead forecasts: a
    # row's inputs use only earlier actual sales, even inside validation/test.
    features = add_time_series_features(sales).dropna(
        subset=["sales_lag_1", "sales_lag_7", "rolling_mean_7"]
    )
    train, validation, test = chronological_split(features)
    for name, frame in [("Train", train), ("Validation", validation), ("Test", test)]:
        print(f"{name}: {frame['date'].min().date()} to {frame['date'].max().date()} ({len(frame)} rows)")

    # Fit preprocessing ONLY on training rows. Reusing the same fitted object
    # prevents future means, standard deviations, or product categories leaking in.
    preprocessor = NeuralPreprocessor().fit(train)
    train_inputs = preprocessor.transform(train)
    validation_inputs = preprocessor.transform(validation)
    train_targets = torch.tensor(train["units_sold"].tolist(), dtype=torch.float32).unsqueeze(1)
    validation_targets = torch.tensor(
        validation["units_sold"].tolist(), dtype=torch.float32
    ).unsqueeze(1)
    # unsqueeze(1) changes targets from [rows] to [rows, 1], matching model outputs.
    print(f"MLP: {train_inputs.shape[1]} -> 64 -> ReLU -> 32 -> ReLU -> 1 (CPU, seed 42)")
    result = train_mlp(train_inputs, train_targets, validation_inputs, validation_targets)
    print(
        f"Trained {len(result.history)} epochs; selected epoch {result.best_epoch}; "
        f"best validation MSE={result.best_validation_mse:.2f}"
    )

    # Test data is used only AFTER training and validation-based model selection.
    test_inputs = preprocessor.transform(test)
    comparison = test.copy()
    comparison["moving_average"] = predict_baseline(test)
    # Tensors carry row order, not pandas labels. Both predictions use this exact
    # same test frame; converting to a list preserves that positional alignment.
    comparison["mlp"] = predict_neural(result.model, test_inputs).tolist()
    print("One-day-ahead forecasts, updated daily with observed sales.")
    print("MLP assumes the forecast day's price and promotion are known in advance.")
    records = []
    for product, frame in [("Overall", comparison), *list(comparison.groupby("product_id"))]:
        for model_name in ["moving_average", "mlp"]:
            records.append({
                "product": product,
                "model": model_name,
                **evaluate(frame["units_sold"], frame[model_name]),
            })
    print("MAE/RMSE are in sales units; WAPE is a percentage.")
    print(pd.DataFrame(records).to_string(index=False, float_format=lambda value: f"{value:.2f}"))


if __name__ == "__main__":
    main()
