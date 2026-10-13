"""Run an explicitly requested experiment, independently of the dashboard."""

from dataclasses import dataclass
from math import isfinite

import pandas as pd
import torch

from ai_business_engine.evaluation.metrics import evaluate
from ai_business_engine.features.neural import NeuralPreprocessor
from ai_business_engine.features.time_series import add_time_series_features
from ai_business_engine.models.baselines.moving_average import predict as baseline
from ai_business_engine.models.neural.mlp import predict as neural
from ai_business_engine.training.splits import chronological_split
from ai_business_engine.training.train_mlp import TrainingResult, train_mlp


@dataclass
class ForecastExperiment:
    preprocessor: NeuralPreprocessor
    training: TrainingResult
    splits: dict[str, pd.DataFrame]
    comparison: pd.DataFrame
    metrics: pd.DataFrame
    selected_model: str
    relative_wape_improvement: float | None


def run_experiment(sales: pd.DataFrame, *, validation_days: int = 30,
                   test_days: int = 30, max_epochs: int = 100,
                   patience: int = 15) -> ForecastExperiment:
    """Evaluate daily updated one-day forecasts using validated sales data.

    The caller loads sales through load_sales first. No disk writes occur.
    Later test rows may use earlier *observed* test sales as lags. This evaluates
    a daily updated forecast, not a forecast of the whole test period at once.
    """
    features = add_time_series_features(sales).dropna(
        subset=["sales_lag_1", "sales_lag_7", "rolling_mean_7"]
    )
    train, validation, test = chronological_split(features, validation_days, test_days)
    preprocessor = NeuralPreprocessor().fit(train)
    train_inputs = preprocessor.transform(train)
    val_inputs = preprocessor.transform(validation)
    targets = lambda frame: torch.tensor(frame["units_sold"].tolist(), dtype=torch.float32).unsqueeze(1)
    result = train_mlp(train_inputs, targets(train), val_inputs, targets(validation),
                       max_epochs=max_epochs, patience=patience, seed=42)

    # Choose the model using validation ONLY, before looking at test metrics.
    val_scores = {
        "moving_average": evaluate(validation["units_sold"], baseline(validation)),
        "mlp": evaluate(validation["units_sold"], neural(result.model, val_inputs).tolist()),
    }
    score = "WAPE" if isfinite(val_scores["moving_average"]["WAPE"]) else "MAE"
    selected = min(val_scores, key=lambda name: val_scores[name][score])
    comparison = test.copy()
    comparison["moving_average"] = baseline(test)
    comparison["mlp"] = neural(result.model, preprocessor.transform(test)).tolist()
    records = [{"period": "Validation", "model": name, **values} for name, values in val_scores.items()]
    test_scores = {}
    for name in ("moving_average", "mlp"):
        test_scores[name] = evaluate(comparison["units_sold"], comparison[name])
        records.append({"period": "Test", "model": name, **test_scores[name]})
    base_wape, mlp_wape = test_scores["moving_average"]["WAPE"], test_scores["mlp"]["WAPE"]
    improvement = (100 * (base_wape - mlp_wape) / base_wape
                   if isfinite(base_wape) and base_wape > 0 and isfinite(mlp_wape) else None)
    return ForecastExperiment(preprocessor, result,
                              {"Training": train, "Validation": validation, "Test": test},
                              comparison, pd.DataFrame(records), selected, improvement)
