"""Check time-series correctness with the standard-library test runner."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from ai_business_engine.evaluation.metrics import evaluate
from ai_business_engine.experiment import split_by_time
from ai_business_engine.features.time_series import add_time_series_features
from ai_business_engine.ingestion.sales import load_sales
from ai_business_engine.ingestion.synthetic import generate_sample_sales
from ai_business_engine.models.baselines.moving_average import predict


class BaselinePipelineTests(unittest.TestCase):
    def test_generated_data_and_full_pipeline(self):
        with TemporaryDirectory() as directory:
            path = generate_sample_sales(Path(directory) / "sample.csv")
            second = generate_sample_sales(Path(directory) / "second.csv")
            self.assertEqual(path.read_bytes(), second.read_bytes())
            with self.assertRaises(FileExistsError):
                generate_sample_sales(path)
            sales = load_sales(path)
            self.assertEqual(len(sales), 730)
            self.assertEqual(sales.groupby("product_id").size().tolist(), [365, 365])
            self.assertEqual(sales["date"].nunique(), 365)
            self.assertTrue((sales["units_sold"] >= 0).all())
            features = add_time_series_features(sales).dropna()
            train, test = split_by_time(features)
            self.assertEqual(len(test), 60)
            self.assertEqual(test["date"].min(), pd.Timestamp("2025-12-02"))
            self.assertLess(train["date"].max(), test["date"].min())
            self.assertEqual(set(train["product_id"]), set(test["product_id"]))
            scores = evaluate(test["units_sold"], predict(test))
            self.assertTrue(all(math.isfinite(value) for value in scores.values()))

    def test_features_isolate_products_and_exclude_current_and_future_sales(self):
        dates = pd.date_range("2025-01-01", periods=10)
        sales = pd.DataFrame({
            "date": list(dates) * 2,
            "product_id": ["A"] * 10 + ["B"] * 10,
            "units_sold": list(range(1, 11)) + list(range(101, 111)),
        })
        # Deliberately scramble input to ensure dates are sorted before lagging.
        features = add_time_series_features(sales.sample(frac=1, random_state=1))
        for product, expected_mean in [("A", 4.0), ("B", 104.0)]:
            rows = features.loc[features["product_id"] == product]
            self.assertTrue(rows.iloc[:7]["rolling_mean_7"].isna().all())
            self.assertEqual(rows.iloc[7]["rolling_mean_7"], expected_mean)
            self.assertEqual(rows.iloc[7]["sales_lag_1"], expected_mean + 3)
            self.assertEqual(rows.iloc[7]["sales_lag_7"], expected_mean - 3)
        changed = sales.copy()
        changed.loc[changed["date"] >= dates[7], "units_sold"] = 9999
        changed_features = add_time_series_features(changed)
        columns = ["sales_lag_1", "sales_lag_7", "rolling_mean_7"]
        pd.testing.assert_frame_equal(
            features.loc[features["date"] <= dates[7], columns],
            changed_features.loc[changed_features["date"] <= dates[7], columns],
        )
        valid = features.dropna()
        predictions = predict(valid)
        self.assertEqual(predictions.iloc[0], 4.0)
        self.assertEqual(predictions.iloc[3], 104.0)
        with self.assertRaises(ValueError):
            predict(features)

    def test_metrics_and_edge_cases(self):
        scores = evaluate([10, 20], [12, 16])
        self.assertEqual(scores["MAE"], 3)
        self.assertAlmostEqual(scores["RMSE"], math.sqrt(10))
        self.assertEqual(scores["WAPE"], 20)
        self.assertTrue(math.isnan(evaluate([0, 0], [1, 2])["WAPE"]))
        for actual, predicted in [([], []), ([1], [1, 2]), ([1], [float("nan")])]:
            with self.subTest(actual=actual, predicted=predicted):
                with self.assertRaises(ValueError):
                    evaluate(actual, predicted)

    def test_ingestion_rejects_invalid_daily_data(self):
        with TemporaryDirectory() as directory:
            path = generate_sample_sales(Path(directory) / "sample.csv")
            sales = pd.read_csv(path)
            invalid_cases = [
                sales.drop(columns="price"),
                pd.concat([sales, sales.iloc[[0]]]),
                sales.drop(index=2),  # A missing day is not automatically zero demand.
                sales.assign(units_sold=-1),
                sales.assign(price=float("inf")),
                sales.assign(promotion=2),
            ]
            for invalid in invalid_cases:
                invalid.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    load_sales(path)

    def test_split_rejects_insufficient_history(self):
        sales = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=10)})
        for test_days in [0, 30]:
            with self.assertRaises(ValueError):
                split_by_time(sales, test_days=test_days)


if __name__ == "__main__":
    unittest.main()
