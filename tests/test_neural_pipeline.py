"""Check chronology, leakage, tensor shapes, and the neural training workflow."""

import math
import unittest
from unittest.mock import patch

import pandas as pd
import torch
from torch import nn

from ai_business_engine.evaluation.metrics import evaluate
from ai_business_engine.experiment import split_by_time
from ai_business_engine.features.neural import CONTINUOUS_FEATURES, NeuralPreprocessor
from ai_business_engine.features.time_series import add_time_series_features
from ai_business_engine.models.baselines.moving_average import predict as predict_baseline
from ai_business_engine.models.neural.mlp import DemandMLP, predict
from ai_business_engine.training.splits import chronological_split
from ai_business_engine.training.train_mlp import train_mlp


class NeuralPipelineTests(unittest.TestCase):
    @staticmethod
    def example_features() -> pd.DataFrame:
        """Use small in-memory data so neural tests need no files or downloads."""
        rows = []
        for product, base, price in [("A", 20, 10), ("B", 50, 15)]:
            for day, date in enumerate(pd.date_range("2025-01-01", periods=100)):
                rows.append({
                    "date": date,
                    "product_id": product,
                    "units_sold": base + day % 7,
                    "price": price,
                    "promotion": int(day % 4 == 0),
                })
        return add_time_series_features(pd.DataFrame(rows)).dropna()

    def test_chronological_split_matches_baseline_test_period(self):
        features = self.example_features()
        # Input order must not determine partition membership.
        train, validation, test = chronological_split(features.sample(frac=1, random_state=7))
        self.assertEqual(len(train), 66)
        self.assertEqual(len(validation), 60)
        self.assertEqual(len(test), 60)
        self.assertLess(train["date"].max(), validation["date"].min())
        self.assertLess(validation["date"].max(), test["date"].min())
        self.assertEqual(validation["date"].min(), pd.Timestamp("2025-02-10"))
        self.assertEqual(test["date"].min(), pd.Timestamp("2025-03-12"))
        for frame in (train, validation, test):
            self.assertTrue(frame["date"].is_monotonic_increasing)
            self.assertEqual(set(frame["product_id"]), {"A", "B"})
        _, baseline_test = split_by_time(features)
        self.assertEqual(set(test.index), set(baseline_test.index))
        with self.assertRaises(ValueError):
            chronological_split(features, validation_days=100)

    def test_output_shape_for_batches_and_single_rows(self):
        model = DemandMLP(input_size=14)
        self.assertEqual(model(torch.zeros(4, 14)).shape, (4, 1))
        self.assertEqual(model(torch.zeros(1, 14)).shape, (1, 1))
        # Prediction removes only the output-column dimension, never the row
        # dimension. A one-row forecast must still be a sequence of length one.
        predictions = predict(model, torch.zeros(1, 14))
        self.assertEqual(predictions.shape, (1,))
        self.assertFalse(predictions.requires_grad)

    def test_preprocessing_uses_training_statistics_only(self):
        train = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=4),
            "product_id": ["A", "B", "A", "B"],
            "sales_lag_1": [10, 20, 30, 40],
            "sales_lag_7": [10, 20, 30, 40],
            "rolling_mean_7": [10, 20, 30, 40],
            "price": [5, 5, 5, 5],  # Constant training column must not divide by zero.
            "promotion": [0, 1, 0, 1],
            "units_sold": [12, 22, 32, 42],
        })
        processor = NeuralPreprocessor().fit(train)
        original_inputs = processor.transform(train)
        self.assertEqual(original_inputs.shape, (4, 14))
        self.assertEqual(processor.means["sales_lag_1"], 25)
        self.assertAlmostEqual(processor.scales["sales_lag_1"], math.sqrt(125))
        self.assertEqual(processor.scales["price"], 1)
        torch.testing.assert_close(original_inputs[:, :3].mean(dim=0), torch.zeros(3))
        torch.testing.assert_close(original_inputs[:, 3], torch.zeros(4))
        # Exactly one weekday and one product flag must be active per row.
        torch.testing.assert_close(original_inputs[:, 5:12].sum(dim=1), torch.ones(4))
        torch.testing.assert_close(original_inputs[:, 12:].sum(dim=1), torch.ones(4))

        saved_means = processor.means.copy()
        saved_scales = processor.scales.copy()
        for extreme in [1000, 10000]:
            # Mimic validation/test values far outside the training range.
            # Transform must use the old means/scales instead of normalizing
            # this new batch to its own mean (which would conceal leakage).
            future = train.iloc[[0]].copy()
            future[CONTINUOUS_FEATURES] = extreme
            future["date"] = pd.Timestamp("2025-02-01")
            transformed = processor.transform(future)
            self.assertAlmostEqual(transformed[0, 0].item(), (extreme - 25) / math.sqrt(125), places=4)
            self.assertEqual(transformed[0, 3].item(), extreme - 5)
        pd.testing.assert_series_equal(processor.means, saved_means)
        pd.testing.assert_series_equal(processor.scales, saved_scales)
        self.assertEqual(processor.products, ["A", "B"])
        # Actual target values must never become neural input columns.
        torch.testing.assert_close(
            processor.transform(train.assign(units_sold=999999)), original_inputs
        )

    def test_preprocessing_rejects_unfitted_and_unseen_products(self):
        features = self.example_features()
        with self.assertRaises(ValueError):
            NeuralPreprocessor().transform(features)
        processor = NeuralPreprocessor().fit(features.loc[features["product_id"] == "A"])
        with self.assertRaises(ValueError):
            processor.transform(features.loc[features["product_id"] == "B"])
        # The rejected future category did not get added to the vocabulary.
        self.assertEqual(processor.products, ["A"])

    def test_promotion_is_optional_without_changing_synthetic_defaults(self):
        features = self.example_features()
        default = NeuralPreprocessor().fit(features).transform(features)
        explicit = NeuralPreprocessor(include_promotion=True).fit(features).transform(features)
        torch.testing.assert_close(default, explicit, rtol=0, atol=0)
        without_flag = features.drop(columns="promotion")
        omitted = NeuralPreprocessor(include_promotion=False).fit(without_flag).transform(without_flag)
        self.assertEqual(omitted.shape[1], 13)
        # Only the promotion column (position 4) disappears. All other inputs
        # retain their values and relative order, including product encoding.
        torch.testing.assert_close(omitted, torch.cat([default[:, :4], default[:, 5:]], dim=1))
        with self.assertRaises(KeyError):
            NeuralPreprocessor().fit(without_flag).transform(without_flag)

    def test_training_generates_repeatable_aligned_predictions(self):
        train, validation, test = chronological_split(self.example_features())
        processor = NeuralPreprocessor().fit(train)
        train_inputs = processor.transform(train)
        validation_inputs = processor.transform(validation)
        train_targets = torch.tensor(train["units_sold"].tolist(), dtype=torch.float32).unsqueeze(1)
        validation_targets = torch.tensor(validation["units_sold"].tolist(), dtype=torch.float32).unsqueeze(1)
        arguments = (train_inputs, train_targets, validation_inputs, validation_targets)
        first = train_mlp(*arguments, max_epochs=8, patience=3)
        second = train_mlp(*arguments, max_epochs=8, patience=3)
        test_inputs = processor.transform(test)
        predictions = predict(first.model, test_inputs)
        torch.testing.assert_close(predictions, predict(second.model, test_inputs), rtol=0, atol=0)
        self.assertEqual(predictions.shape, (len(test),))
        self.assertTrue(torch.isfinite(predictions).all())
        self.assertFalse(first.model.training)
        # Both models' outputs must fit the exact same ordered observations.
        for forecasts in [predictions.tolist(), predict_baseline(test)]:
            scores = evaluate(test["units_sold"], forecasts)
            self.assertTrue(all(math.isfinite(value) for value in scores.values()))
        # Predicting each row alone must agree with predicting the whole batch.
        separate = torch.cat([predict(first.model, row.unsqueeze(0)) for row in test_inputs])
        torch.testing.assert_close(predictions, separate)

    def test_early_stopping_restores_best_weights(self):
        class ScriptedValidationLoss(nn.Module):
            """Keep real training gradients, but control validation scores."""

            def __init__(self):
                super().__init__()
                self.scores = iter([10.0, 5.0, 6.0, 7.0])

            def forward(self, predictions, targets):
                if torch.is_grad_enabled():
                    return nn.functional.mse_loss(predictions, targets)
                return torch.tensor(next(self.scores))

        inputs = torch.ones(4, 2)
        targets = torch.full((4, 1), 10.0)
        # Validation improves at epoch 2, then worsens twice. Patience=2 must
        # stop at epoch 4 and restore epoch 2, despite later weight updates.
        loss_path = "ai_business_engine.training.train_mlp.nn.MSELoss"
        with patch(loss_path, side_effect=ScriptedValidationLoss):
            stopped = train_mlp(inputs, targets, inputs, targets, max_epochs=10, patience=2)
            reference = train_mlp(inputs, targets, inputs, targets, max_epochs=2, patience=2)
        self.assertEqual(len(stopped.history), 4)
        self.assertEqual(stopped.best_epoch, 2)
        self.assertEqual(stopped.best_validation_mse, 5.0)
        for name, weights in stopped.model.state_dict().items():
            torch.testing.assert_close(weights, reference.model.state_dict()[name], rtol=0, atol=0)

    def test_training_rejects_target_shape_that_would_broadcast(self):
        inputs = torch.ones(4, 2)
        with self.assertRaises(ValueError):
            train_mlp(inputs, torch.ones(4), inputs, torch.ones(4, 1))


if __name__ == "__main__":
    unittest.main()
