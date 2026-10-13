"""Next-day inputs must be complete and must not silently reuse future values."""

import unittest
from unittest.mock import patch

import pandas as pd

from ai_business_engine.forecasting.next_day import forecast_next_day, next_day_features
from ai_business_engine.forecasting.service import run_experiment
from ai_business_engine.ui.common import new_workspace


class NextDayTests(unittest.TestCase):
    def setUp(self):
        workspace = new_workspace(demo=True)
        self.sales, self.future = workspace["sales"], workspace["future_inputs"]

    def test_actual_next_day_lags_and_no_retraining(self):
        features = next_day_features(self.sales, self.future)
        self.assertTrue(features.date.eq(self.sales.date.max() + pd.Timedelta(days=1)).all())
        self.assertNotIn("units_sold", features)
        for _, row in features.iterrows():
            observed = self.sales[self.sales.product_id == row.product_id].tail(7).units_sold
            self.assertEqual(row.sales_lag_1, observed.iloc[-1])
            self.assertEqual(row.sales_lag_7, observed.iloc[0])
            self.assertEqual(row.rolling_mean_7, observed.mean())
        result = run_experiment(self.sales, max_epochs=2)
        means = result.preprocessor.means.copy()
        with patch("ai_business_engine.forecasting.service.train_mlp", side_effect=AssertionError("Must not train")):
            forecasts = forecast_next_day(self.sales, self.future, result)
        self.assertEqual(len(forecasts), 2)
        self.assertFalse(forecasts.isna().any().any())
        self.assertEqual(forecasts.moving_average.tolist(), features.rolling_mean_7.tolist())
        pd.testing.assert_series_equal(result.preprocessor.means, means)

    def test_reject_missing_wrong_dated_and_unknown_future_inputs(self):
        bad_frames = [self.future.drop(columns="price"), self.future.iloc[:1],
                      self.future.assign(date="2025-12-31"), self.future.assign(price=-1),
                      self.future.assign(price=float("nan")), self.future.assign(promotion=2),
                      self.future.assign(product_id="unknown"), pd.concat([self.future, self.future])]
        for frame in bad_frames:
            with self.subTest(columns=list(frame.columns), rows=len(frame)), self.assertRaises(ValueError):
                next_day_features(self.sales, frame)

    def test_reject_gaps_stale_products_and_short_history(self):
        for sales in (self.sales.drop(index=self.sales.index[10]), self.sales.iloc[:-1],
                      self.sales.groupby("product_id").tail(6)):
            with self.assertRaises(ValueError):
                next_day_features(sales, self.future)


if __name__ == "__main__":
    unittest.main()
