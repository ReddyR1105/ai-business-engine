"""The reusable experiment preserves time boundaries and training isolation."""

import unittest
from unittest.mock import patch

import pandas as pd
import torch

from ai_business_engine.evaluation.metrics import evaluate
from ai_business_engine.features.neural import CONTINUOUS_FEATURES
from ai_business_engine.forecasting.service import run_experiment
from ai_business_engine.training.train_mlp import train_mlp
from ai_business_engine.ui.common import DEMO
from ai_business_engine.ingestion.sales import load_sales


class ForecastServiceTests(unittest.TestCase):
    def test_chronology_metrics_and_test_isolation(self):
        sales = load_sales(DEMO / "sales.csv")
        with patch("ai_business_engine.forecasting.service.train_mlp", wraps=train_mlp) as trainer:
            result = run_experiment(sales, max_epochs=3)
        train, validation, test = [result.splits[name] for name in ("Training", "Validation", "Test")]
        self.assertLess(train.date.max(), validation.date.min())
        self.assertLess(validation.date.max(), test.date.min())
        self.assertTrue(set(train.index).isdisjoint(test.index))
        args = trainer.call_args.args
        self.assertEqual(args[0].shape[0], len(train))
        self.assertEqual(args[2].shape[0], len(validation))
        torch.testing.assert_close(args[1].squeeze(1), torch.tensor(train.units_sold.tolist(), dtype=torch.float32))
        pd.testing.assert_series_equal(result.preprocessor.means, train[CONTINUOUS_FEATURES].astype(float).mean())
        pd.testing.assert_index_equal(result.comparison.index, test.index)
        for name in ("moving_average", "mlp"):
            actual = evaluate(test.units_sold, result.comparison[name])
            row = result.metrics.query("period == 'Test' and model == @name").iloc[0]
            for metric in actual:
                self.assertAlmostEqual(row[metric], actual[metric])
        validation_scores = result.metrics.query("period == 'Validation'")
        self.assertEqual(result.selected_model, validation_scores.sort_values("WAPE").iloc[0].model)

        # An extreme TEST change must leave training weights/scaling/selection
        # identical. This catches accidental fitting or selection on test data.
        changed = sales.copy()
        changed.loc[changed.date >= test.date.min(), ["units_sold", "price"]] = 10000
        other = run_experiment(changed, max_epochs=3)
        pd.testing.assert_series_equal(other.preprocessor.means, result.preprocessor.means)
        self.assertEqual(other.selected_model, result.selected_model)
        self.assertEqual(other.training.history, result.training.history)
        for name, weight in result.training.model.state_dict().items():
            torch.testing.assert_close(weight, other.training.model.state_dict()[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
