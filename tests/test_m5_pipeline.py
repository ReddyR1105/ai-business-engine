"""Test the M5 adapter with artificial tables; never read the real dataset."""

from contextlib import redirect_stdout
from io import StringIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import torch

from ai_business_engine.cleaning.m5 import clean_m5_sales
from ai_business_engine.evaluation.metrics import evaluate
from ai_business_engine.features.neural import CONTINUOUS_FEATURES, NeuralPreprocessor
from ai_business_engine.ingestion.m5 import (
    DAY_COLUMNS, TEST_END_DAY, TRAIN_END_DAY, load_m5, select_products, validate_calendar,
)
from ai_business_engine.m5_experiment import compare_models, main, prepare_m5_splits, relative_wape_improvement
from ai_business_engine.models.baselines.moving_average import predict as predict_baseline
from ai_business_engine.models.neural.mlp import DemandMLP
from ai_business_engine.training.train_mlp import TrainingResult


class M5PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # All 1,941 dates are needed to check the actual benchmark boundaries,
        # but only 22 candidate products and one distractor store are necessary.
        cls.calendar_source = pd.DataFrame({
            "d": DAY_COLUMNS,
            "date": pd.date_range("2011-01-29", periods=TEST_END_DAY),
            "wm_yr_wk": [11101 + day // 7 for day in range(TEST_END_DAY)],
        })
        rows = []
        for item in range(22):
            row = {"item_id": f"ITEM_{item:02d}", "store_id": "CA_1", "dept_id": "FOODS_1",
                   "cat_id": "FOODS", "state_id": "CA"}
            row.update({day: 0 if number % 10 == 0 else 30 - item
                        for number, day in enumerate(DAY_COLUMNS, start=1)})
            rows.append(row)
        other_store = rows[0].copy()
        other_store["store_id"] = "CA_2"
        other_store.update({day: 999999 for day in DAY_COLUMNS})
        cls.wide = pd.DataFrame(rows + [other_store])
        cls.price_source = pd.DataFrame([
            {"store_id": "CA_1", "item_id": f"ITEM_{item:02d}", "wm_yr_wk": week,
             "sell_price": 10.0 + item + week - 11101}
            for item in range(22) for week in cls.calendar_source["wm_yr_wk"].unique()
        ] + [{"store_id": "CA_2", "item_id": "ITEM_00", "wm_yr_wk": 11101, "sell_price": 9999.0}])
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            cls.wide.to_csv(directory / "sales_train_evaluation.csv", index=False)
            cls.calendar_source.to_csv(directory / "calendar.csv", index=False)
            cls.price_source.to_csv(directory / "sell_prices.csv", index=False)
            cls.sales, cls.prices, cls.calendar = load_m5(directory)
        cls.cleaned = clean_m5_sales(cls.sales, cls.prices, cls.calendar)
        cls.train, cls.validation, cls.test = prepare_m5_splits(cls.cleaned)

    def test_missing_files_fail_without_creating_data(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "sales_train_evaluation.csv"):
                load_m5(directory)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_loader_selects_exactly_twenty_items_and_joins_calendar(self):
        self.assertEqual(len(self.sales), 20 * 1941)
        self.assertEqual(set(self.sales["store_id"]), {"CA_1"})
        self.assertEqual(set(self.sales["item_id"]), {f"ITEM_{item:02d}" for item in range(20)})
        self.assertEqual(self.sales["product_id"].nunique(), 20)
        first = self.sales.loc[(self.sales["item_id"] == "ITEM_00") & (self.sales["day_number"] == 1)].iloc[0]
        self.assertEqual(first["units_sold"], 30)
        self.assertEqual(first["date"], pd.Timestamp("2011-01-29"))
        self.assertEqual(first["wm_yr_wk"], 11101)
        self.assertEqual(first["product_id"], "CA_1::ITEM_00")
        self.assertFalse(self.sales.duplicated(["product_id", "date"]).any())

    def test_selection_ignores_future_sales_and_breaks_ties_by_item(self):
        selected = select_products(self.wide)["item_id"].tolist()
        changed = self.wide.copy()
        future_days = DAY_COLUMNS[TRAIN_END_DAY:]
        changed.loc[changed["item_id"] == "ITEM_21", future_days] = 99999999
        self.assertEqual(select_products(changed)["item_id"].tolist(), selected)
        # A training-period change, unlike a future change, is allowed to matter.
        changed.loc[changed["item_id"] == "ITEM_21", DAY_COLUMNS[:TRAIN_END_DAY]] = 1000
        self.assertIn("ITEM_21", select_products(changed)["item_id"].tolist())
        tied = self.wide.copy()
        tied[DAY_COLUMNS[:TRAIN_END_DAY]] = 1
        self.assertEqual(select_products(tied)["item_id"].tolist(), sorted(selected))
        with self.assertRaisesRegex(ValueError, "at least 20"):
            select_products(self.wide.iloc[:19])

    def test_calendar_checks_every_mapping_and_week_boundary(self):
        expected = {1885: "2016-03-27", 1886: "2016-03-28", 1913: "2016-04-24",
                    1914: "2016-04-25", 1941: "2016-05-22"}
        for day, date in expected.items():
            self.assertEqual(self.calendar.loc[self.calendar["day_number"] == day, "date"].iloc[0], pd.Timestamp(date))
        bad_date = self.calendar_source.copy()
        bad_date.loc[400, "date"] += pd.Timedelta(days=1)
        bad_week = self.calendar_source.copy()
        bad_week.loc[7, "wm_yr_wk"] = 11101
        for invalid in [bad_date, bad_week, self.calendar_source.drop(index=100),
                        pd.concat([self.calendar_source, self.calendar_source.iloc[[0]]])]:
            with self.subTest(kind=len(invalid)):
                with self.assertRaises(ValueError):
                    validate_calendar(invalid)

    def test_price_is_available_only_after_week_end_and_for_exact_store(self):
        item = self.cleaned.loc[self.cleaned["item_id"] == "ITEM_00"].set_index("day_number")
        self.assertTrue(item.loc[1:7, "price"].isna().all())
        self.assertEqual(item.loc[8, "price"], 10)
        self.assertEqual(item.loc[14, "price"], 10)
        self.assertEqual(item.loc[15, "price"], 11)
        self.assertEqual(item.loc[8, "price_available_from"], pd.Timestamp("2011-02-05"))
        known = self.cleaned.dropna(subset=["price"])
        self.assertTrue((known["price_available_from"] <= known["date"]).all())
        # Even if the cleaner sees another store's prices, the join must ignore them.
        distractor = self.price_source.loc[self.price_source["store_id"] == "CA_2"]
        with_other_store = clean_m5_sales(self.sales, pd.concat([self.prices, distractor]), self.calendar)
        pd.testing.assert_frame_equal(with_other_store, self.cleaned)
        # No data from the final unfinished week is available within the test set.
        future = self.prices.copy()
        future.loc[future["wm_yr_wk"] == self.calendar["wm_yr_wk"].max(), "sell_price"] = 999999
        pd.testing.assert_frame_equal(clean_m5_sales(self.sales, future, self.calendar), self.cleaned)

    def test_missing_price_weeks_forward_fill_without_backfill_or_lost_dates(self):
        missing_week = self.prices.loc[~((self.prices["item_id"] == "ITEM_00") & (self.prices["wm_yr_wk"] == 11102))]
        cleaned = clean_m5_sales(self.sales, missing_week, self.calendar)
        item = cleaned.loc[cleaned["item_id"] == "ITEM_00"].set_index("day_number")
        self.assertEqual(item.loc[15, "price"], 10)
        self.assertEqual(item.loc[21, "price"], 10)
        self.assertEqual(item.loc[22, "price"], 12)
        self.assertEqual(len(cleaned), len(self.sales))
        leading = self.prices.loc[~((self.prices["item_id"] == "ITEM_00") & (self.prices["wm_yr_wk"] <= 11102))]
        cleaned = clean_m5_sales(self.sales, leading, self.calendar)
        item = cleaned.loc[cleaned["item_id"] == "ITEM_00"].set_index("day_number")
        self.assertTrue(item.loc[1:21, "price"].isna().all())
        self.assertEqual(item.loc[20, "units_sold"], 0)
        train, _, _ = prepare_m5_splits(cleaned)
        first_usable = train.loc[train["item_id"] == "ITEM_00"].iloc[0]
        self.assertEqual(first_usable["day_number"], 22)
        self.assertEqual(first_usable["sales_lag_7"], 30)  # Original day 15, not seven filtered rows ago.
        zeros = train.loc[(train["item_id"] == "ITEM_00") & (train["day_number"] == 30)]
        self.assertEqual(zeros["units_sold"].iloc[0], 0)

    def test_missing_or_invalid_observations_are_rejected(self):
        invalid_sales = [self.sales.drop(index=10), self.sales.assign(units_sold=float("nan")),
                         self.sales.assign(units_sold=-1), self.sales.assign(units_sold=float("inf")),
                         pd.concat([self.sales, self.sales.iloc[[0]]])]
        for invalid in invalid_sales:
            with self.assertRaises(ValueError):
                clean_m5_sales(invalid, self.prices, self.calendar)
        for invalid in [self.prices.assign(sell_price=0), self.prices.assign(item_id=None),
                        self.prices.assign(sell_price=float("inf")), pd.concat([self.prices, self.prices.iloc[[0]]])]:
            with self.assertRaises(ValueError):
                clean_m5_sales(self.sales, invalid, self.calendar)
        no_item_prices = self.prices.loc[self.prices["item_id"] != "ITEM_00"]
        cleaned = clean_m5_sales(self.sales, no_item_prices, self.calendar)
        with self.assertRaisesRegex(ValueError, "All 20"):
            prepare_m5_splits(cleaned)

    def test_missing_reported_prices_use_only_earlier_available_information(self):
        prices = self.prices.copy()
        # A missing later report leaves the older known price in effect.
        prices.loc[(prices["item_id"] == "ITEM_00") & (prices["wm_yr_wk"] == 11102), "sell_price"] = float("nan")
        cleaned = clean_m5_sales(self.sales, prices, self.calendar)
        item = cleaned.loc[cleaned["item_id"] == "ITEM_00"].set_index("day_number")
        self.assertEqual(item.loc[15, "price"], 10)
        self.assertEqual(item.loc[21, "price"], 10)
        self.assertEqual(item.loc[22, "price"], 12)
        # If the earlier report is also missing, none of these leading rows can
        # use the future price. Keep the rows for lagging; remove them afterward.
        prices.loc[(prices["item_id"] == "ITEM_00") & (prices["wm_yr_wk"] == 11101), "sell_price"] = float("nan")
        cleaned = clean_m5_sales(self.sales, prices, self.calendar)
        item = cleaned.loc[cleaned["item_id"] == "ITEM_00"].set_index("day_number")
        self.assertTrue(item.loc[1:21, "price"].isna().all())
        self.assertEqual(len(cleaned), len(self.sales))
        train, _, _ = prepare_m5_splits(cleaned)
        row = train.loc[train["item_id"] == "ITEM_00"].iloc[0]
        self.assertEqual(row["day_number"], 22)
        self.assertEqual(row["sales_lag_7"], 30)

    def test_residual_missing_prices_are_dropped_after_lagging_for_both_models(self):
        # Exercise the final filtering contract directly by inserting unresolved
        # prices in each partition. Never remove their underlying sales history.
        sales = self.cleaned.copy()
        missing = ((sales["item_id"] == "ITEM_00") & sales["day_number"].isin([100, 1890, 1920]))
        missing |= (sales["item_id"] == "ITEM_19") & (sales["day_number"] >= 1914)
        sales.loc[missing, "price"] = float("nan")
        train, validation, test = prepare_m5_splits(sales)
        self.assertEqual(len(train), len(self.train) - 1)
        self.assertEqual(len(validation), 559)
        self.assertEqual(len(test), 531)
        self.assertEqual(set(train["product_id"]), set(self.train["product_id"]))
        self.assertNotIn("CA_1::ITEM_19", set(test["product_id"]))
        for frame in (train, validation, test):
            self.assertFalse(frame["price"].isna().any())
        # d_1920 has zero observed sales and missing price. d_1921 must retain
        # that zero as lag_1; d_1927 must retain it as lag_7 despite row removal.
        item = test.loc[test["item_id"] == "ITEM_00"].set_index("day_number")
        self.assertNotIn(1920, item.index)
        self.assertEqual(item.loc[1921, "sales_lag_1"], 0)
        self.assertEqual(item.loc[1927, "sales_lag_7"], 0)
        self.assertEqual(item.loc[1930, "units_sold"], 0)

        result = TrainingResult(DemandMLP(31), [], 1, 1.0)
        with patch("ai_business_engine.m5_experiment.train_mlp", return_value=result), \
             patch("ai_business_engine.m5_experiment.predict_neural", return_value=torch.ones(len(test))) as neural, \
             patch("ai_business_engine.m5_experiment.predict_baseline", wraps=predict_baseline) as baseline, \
             patch("ai_business_engine.m5_experiment.evaluate", wraps=evaluate) as metrics:
            _, comparison, _ = compare_models(train, validation, test)
        pd.testing.assert_frame_equal(baseline.call_args.args[0], test)
        processor = NeuralPreprocessor(include_promotion=False).fit(train)
        torch.testing.assert_close(neural.call_args.args[1], processor.transform(test))
        pd.testing.assert_frame_equal(comparison[test.columns], test)
        self.assertEqual(len(comparison), 531)
        # The overall metrics for each model receive the same actual values,
        # dates/order/index, with no larger baseline-only evaluation subset.
        for call in metrics.call_args_list[:2]:
            pd.testing.assert_series_equal(call.args[0], test["units_sold"])

    def test_empty_partition_after_price_filtering_fails_clearly(self):
        sales = self.cleaned.copy()
        sales.loc[sales["day_number"] >= 1914, "price"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Each M5 partition needs usable rows"):
            prepare_m5_splits(sales)

    def test_summary_prints_all_selected_ids_and_excluded_row_counts(self):
        cleaned = self.cleaned.copy()
        cleaned.loc[(cleaned["item_id"] == "ITEM_00") & (cleaned["day_number"] == 1920), "price"] = float("nan")
        result = TrainingResult(DemandMLP(31), [], 1, 1.0)
        output = StringIO()
        # Run only a mocked entry point inside this automated test. The loader
        # cannot access real files, and comparison cannot start model training.
        with patch("ai_business_engine.m5_experiment.load_m5", return_value=(self.sales, self.prices, self.calendar)), \
             patch("ai_business_engine.m5_experiment.clean_m5_sales", return_value=cleaned), \
             patch("ai_business_engine.m5_experiment.compare_models", return_value=(result, self.test, pd.DataFrame())), \
             redirect_stdout(output):
            main()
        lines = output.getvalue().splitlines()
        self.assertIn("Selected product IDs (20; sorted by ID; selected using training sales only):", lines)
        printed_ids = [line.strip() for line in lines if line.startswith("  CA_1::")]
        self.assertEqual(printed_ids, sorted(self.sales["product_id"].unique()))
        self.assertIn("  Retained products: 20/20; excluded rows: 1; rows with unavailable price: 1", lines)

    def test_fixed_splits_have_no_overlap_and_keep_zero_sales(self):
        train, validation, test = self.train, self.validation, self.test
        self.assertEqual((train["day_number"].min(), train["day_number"].max()), (8, 1885))
        self.assertEqual((validation["day_number"].min(), validation["day_number"].max()), (1886, 1913))
        self.assertEqual((test["day_number"].min(), test["day_number"].max()), (1914, 1941))
        self.assertEqual(len(validation), 560)
        self.assertEqual(len(test), 560)
        self.assertLess(train["date"].max(), validation["date"].min())
        self.assertLess(validation["date"].max(), test["date"].min())
        for first, second in [(train, validation), (train, test), (validation, test)]:
            self.assertFalse(set(first.index) & set(second.index))
        for frame in (train, validation, test):
            self.assertTrue(frame["date"].is_monotonic_increasing)
            self.assertEqual(frame["product_id"].nunique(), 20)
            self.assertTrue(frame["units_sold"].eq(0).any())

    def test_future_sales_do_not_change_training_validation_or_first_test_features(self):
        altered = self.cleaned.copy()
        altered.loc[altered["day_number"] >= 1914, "units_sold"] = 999999
        train, validation, test = prepare_m5_splits(altered)
        pd.testing.assert_frame_equal(train, self.train)
        pd.testing.assert_frame_equal(validation, self.validation)
        columns = ["sales_lag_1", "sales_lag_7", "rolling_mean_7"]
        pd.testing.assert_frame_equal(test.loc[test["day_number"] == 1914, columns],
                                      self.test.loc[self.test["day_number"] == 1914, columns])

    def test_preprocessing_is_fitted_on_training_only(self):
        processor = NeuralPreprocessor(include_promotion=False).fit(self.train)
        means, scales, products = processor.means.copy(), processor.scales.copy(), processor.products.copy()
        original = processor.transform(self.train)
        self.assertEqual(original.shape[1], 31)
        pd.testing.assert_series_equal(means, self.train[CONTINUOUS_FEATURES].astype(float).mean())
        for frame in (self.validation, self.test):
            altered = frame.copy()
            altered[CONTINUOUS_FEATURES] = 1000000
            processor.transform(altered)
        pd.testing.assert_series_equal(processor.means, means)
        pd.testing.assert_series_equal(processor.scales, scales)
        self.assertEqual(processor.products, products)
        torch.testing.assert_close(processor.transform(self.train), original)

    def test_final_test_values_never_enter_training_and_comparison_rows_match(self):
        events = []
        calls = []
        fitted_rows = []

        class TrackedPreprocessor(NeuralPreprocessor):
            def fit(self, frame):
                fitted_rows.append(frame.copy())
                events.append("fit")
                return super().fit(frame)

            def transform(self, frame):
                events.append(f"transform_{frame['day_number'].min()}")
                return super().transform(frame)

        def fake_train(*arguments):
            events.append("train")
            calls.append(tuple(tensor.clone() for tensor in arguments))
            return TrainingResult(DemandMLP(arguments[0].shape[1]), [], 1, 1.0)

        # Mock only optimization/prediction: the actual preprocessing, splitting,
        # baseline prediction, and metrics still run on the artificial fixture.
        with patch("ai_business_engine.m5_experiment.NeuralPreprocessor", TrackedPreprocessor), \
             patch("ai_business_engine.m5_experiment.train_mlp", side_effect=fake_train), \
             patch("ai_business_engine.m5_experiment.predict_neural", return_value=torch.ones(len(self.test))):
            _, comparison, report = compare_models(self.train, self.validation, self.test)
            self.assertEqual(events, ["fit", "transform_8", "transform_1886", "train", "transform_1914"])
            # Perturb held-out targets AND inputs. Neither may affect arguments
            # supplied to optimization, validation, or the fitted preprocessor.
            altered = self.test.copy()
            altered[CONTINUOUS_FEATURES] = 999999
            altered["units_sold"] = 999999
            compare_models(self.train, self.validation, altered)
        for fit_rows in fitted_rows:
            pd.testing.assert_frame_equal(fit_rows, self.train)
        expected = NeuralPreprocessor(include_promotion=False).fit(self.train)
        torch.testing.assert_close(calls[0][0], expected.transform(self.train))
        torch.testing.assert_close(calls[0][2], expected.transform(self.validation))
        torch.testing.assert_close(calls[0][1].squeeze(1), torch.tensor(self.train["units_sold"].tolist(), dtype=torch.float32))
        torch.testing.assert_close(calls[0][3].squeeze(1), torch.tensor(self.validation["units_sold"].tolist(), dtype=torch.float32))
        for original, changed in zip(calls[0], calls[1]):
            torch.testing.assert_close(original, changed, rtol=0, atol=0)
        pd.testing.assert_frame_equal(comparison[self.test.columns], self.test)
        pd.testing.assert_series_equal(comparison["moving_average"], predict_baseline(self.test), check_names=False)
        self.assertEqual(len(report), 42)  # Overall plus 20 products, for two models.
        self.assertTrue(report[["MAE", "RMSE", "WAPE"]].notna().all().all())
        overall = report.loc[report["product"] == "Overall"].set_index("model")
        self.assertAlmostEqual(overall.loc["mlp", "relative_WAPE_improvement_pct"],
                               relative_wape_improvement(overall.loc["moving_average", "WAPE"], overall.loc["mlp", "WAPE"]))
        with self.assertRaisesRegex(ValueError, "boundaries"):
            compare_models(self.train, self.test, self.validation)

    def test_relative_wape_improvement_handles_zero_and_undefined_errors(self):
        self.assertEqual(relative_wape_improvement(20, 10), 50)
        self.assertEqual(relative_wape_improvement(10, 20), -100)
        self.assertTrue(math.isnan(relative_wape_improvement(0, 0)))
        self.assertTrue(math.isnan(relative_wape_improvement(float("nan"), 10)))


if __name__ == "__main__":
    unittest.main()
