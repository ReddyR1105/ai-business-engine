"""Check finance CSV validation and calculations with small, known examples."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from ai_business_engine.finance.metrics import add_profit_columns, summarize_finances
from ai_business_engine.finance.trends import daily_trends, monthly_trends
from ai_business_engine.ingestion.finance import load_finance


class FinancePipelineTests(unittest.TestCase):
    HEADER = "date,revenue,expenses,cash_balance\n"
    EXAMPLE = (
        "date,revenue,expenses,cash_balance,inventory_value\n"
        "2026-02-01,1500,900,5500,1800\n"
        "2026-01-01,1000,700,5000,2000\n"
        "2026-01-02,0,100,4900,\n"
    )

    @staticmethod
    def load_example(text: str) -> pd.DataFrame:
        # Exercise a real local CSV read, but never touch company data or M5.
        with TemporaryDirectory() as directory:
            path = Path(directory) / "finance.csv"
            path.write_text(text, encoding="utf-8")
            return load_finance(path)

    def test_load_sorts_dates_and_preserves_optional_unknowns(self):
        finance = self.load_example(self.EXAMPLE)
        self.assertTrue(finance["date"].is_monotonic_increasing)
        self.assertEqual(finance["date"].iloc[0], pd.Timestamp("2026-01-01"))
        self.assertEqual(finance["revenue"].tolist(), [1000, 0, 1500])
        self.assertTrue(pd.isna(finance["inventory_value"].iloc[1]))

    def test_calculates_profit_margin_totals_and_latest_balances(self):
        finance = self.load_example(self.EXAMPLE)
        daily = add_profit_columns(finance)
        self.assertEqual(daily["profit"].tolist(), [300, -100, 600])
        self.assertEqual(daily["profit_margin"].iloc[0], 30)
        self.assertTrue(pd.isna(daily["profit_margin"].iloc[1]))
        self.assertEqual(daily["profit_margin"].iloc[2], 40)
        # Summary must choose the latest date, even if callers reorder the rows.
        summary = summarize_finances(finance.iloc[::-1])
        self.assertEqual(summary["total_revenue"], 2500)
        self.assertEqual(summary["total_expenses"], 1700)
        self.assertEqual(summary["total_profit"], 800)
        self.assertEqual(summary["average_profit_margin"], 35)
        self.assertEqual(summary["latest_cash_balance"], 5500)
        self.assertEqual(summary["latest_cash_balance_date"], "2026-02-01")
        self.assertEqual(summary["latest_inventory_value"], 1800)
        self.assertEqual(summary["latest_inventory_value_date"], "2026-02-01")

    def test_zero_revenue_is_undefined_margin_but_losses_still_count(self):
        finance = self.load_example(self.HEADER + "2026-01-01,0,0,10\n2026-01-02,0,20,-10\n")
        daily = daily_trends(finance)
        self.assertEqual(daily["profit"].tolist(), [0, -20])
        self.assertTrue(daily["profit_margin"].isna().all())
        summary = summarize_finances(finance)
        self.assertIsNone(summary["average_profit_margin"])
        self.assertEqual(summary["total_profit"], -20)
        monthly = monthly_trends(finance)
        self.assertTrue(pd.isna(monthly["profit_margin"].iloc[0]))
        self.assertEqual(monthly["profit"].iloc[0], -20)

    def test_negative_cash_and_negative_profit_are_allowed(self):
        finance = self.load_example(self.HEADER + "2026-01-01,100,150,-50\n")
        summary = summarize_finances(finance)
        self.assertEqual(summary["latest_cash_balance"], -50)
        self.assertEqual(summary["total_profit"], -50)
        self.assertEqual(summary["average_profit_margin"], -50)

    def test_required_columns_and_values_are_rejected_clearly(self):
        valid = {"date": "2026-01-01", "revenue": "100", "expenses": "20", "cash_balance": "80"}
        for column in valid:
            with self.subTest(missing_column=column):
                remaining = {key: value for key, value in valid.items() if key != column}
                text = ",".join(remaining) + "\n" + ",".join(remaining.values()) + "\n"
                with self.assertRaisesRegex(ValueError, "Missing required finance columns"):
                    self.load_example(text)
            for blank in ["", "   "]:
                with self.subTest(missing_value=column, blank=blank):
                    values = valid.copy()
                    values[column] = blank
                    with self.assertRaisesRegex(ValueError, f"Required column '{column}' contains missing"):
                        self.load_example(self.HEADER + ",".join(values.values()) + "\n")

    def test_dates_must_be_valid_unambiguous_and_unique(self):
        for date in ["not-a-date", "2026-02-30", "01/02/2026", "2026-1-2", "2026-01-01T12:00:00"]:
            with self.subTest(date=date):
                with self.assertRaisesRegex(ValueError, "Dates must"):
                    self.load_example(self.HEADER + f"{date},100,20,80\n")
        with self.assertRaisesRegex(ValueError, "duplicate finance dates"):
            self.load_example(self.HEADER + "2026-01-01,100,20,80\n2026-01-01,50,10,120\n")

    def test_empty_files_and_header_only_files_are_rejected(self):
        for text in ["", self.HEADER]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "Finance CSV must contain"):
                    self.load_example(text)

    def test_invalid_and_negative_amounts_are_rejected(self):
        for column in ["revenue", "expenses", "cash_balance", "inventory_value"]:
            for invalid in ["abc", "$100", "inf", "-inf"]:
                with self.subTest(column=column, invalid=invalid):
                    values = {"date": "2026-01-01", "revenue": "100", "expenses": "20",
                              "cash_balance": "80", "inventory_value": "200"}
                    values[column] = invalid
                    text = ",".join(values) + "\n" + ",".join(values.values()) + "\n"
                    with self.assertRaisesRegex(ValueError, f"Column '{column}'"):
                        self.load_example(text)
        for column in ["revenue", "expenses", "inventory_value"]:
            values = {"date": "2026-01-01", "revenue": "100", "expenses": "20",
                      "cash_balance": "80", "inventory_value": "200"}
            values[column] = "-1"
            with self.subTest(negative=column):
                with self.assertRaisesRegex(ValueError, "must not be negative"):
                    self.load_example(",".join(values) + "\n" + ",".join(values.values()) + "\n")

    def test_inventory_is_optional_and_latest_known_value_has_its_date(self):
        finance = self.load_example(self.HEADER + "2026-01-01,100,20,80\n")
        self.assertNotIn("latest_inventory_value", summarize_finances(finance))
        optional_header = self.HEADER.strip() + ",inventory_value\n"
        finance = self.load_example(optional_header + "2026-01-01,100,20,80,200\n2026-01-02,100,20,160,\n")
        summary = summarize_finances(finance)
        self.assertEqual(summary["latest_inventory_value"], 200)
        self.assertEqual(summary["latest_inventory_value_date"], "2026-01-01")
        self.assertEqual(summary["latest_cash_balance_date"], "2026-01-02")
        all_unknown = self.load_example(optional_header + "2026-01-01,100,20,80,\n")
        self.assertIsNone(summarize_finances(all_unknown)["latest_inventory_value"])
        self.assertIsNone(summarize_finances(all_unknown)["latest_inventory_value_date"])

    def test_monthly_grouping_sums_flows_but_uses_last_cash_balance(self):
        finance = self.load_example(self.EXAMPLE)
        monthly = monthly_trends(finance.iloc[::-1])
        self.assertEqual(monthly["month"].tolist(), [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-01")])
        self.assertEqual(monthly["revenue"].tolist(), [1000, 1500])
        self.assertEqual(monthly["expenses"].tolist(), [800, 900])
        self.assertEqual(monthly["profit"].tolist(), [200, 600])
        self.assertEqual(monthly["profit_margin"].tolist(), [20, 40])
        self.assertEqual(monthly["cash_balance"].tolist(), [4900, 5500])
        self.assertEqual(monthly["cash_balance_date"].iloc[0], pd.Timestamp("2026-01-02"))
        self.assertNotIn("inventory_value", monthly.columns)

    def test_monthly_margin_is_not_an_average_of_daily_percentages(self):
        finance = self.load_example(self.HEADER + "2026-01-01,100,0,100\n2026-01-02,900,900,100\n")
        self.assertEqual(summarize_finances(finance)["average_profit_margin"], 50)
        self.assertEqual(monthly_trends(finance)["profit_margin"].iloc[0], 10)

    def test_unreported_dates_and_months_are_not_invented_or_combined_across_years(self):
        finance = self.load_example(self.HEADER + "2027-01-05,200,50,-10\n2026-03-10,50,10,90\n2026-01-01,100,20,50\n")
        self.assertEqual(len(daily_trends(finance)), 3)
        monthly = monthly_trends(finance)
        self.assertEqual(monthly["month"].dt.strftime("%Y-%m").tolist(), ["2026-01", "2026-03", "2027-01"])
        self.assertEqual(monthly["revenue"].tolist(), [100, 50, 200])
        self.assertEqual(monthly["cash_balance"].tolist(), [50, 90, -10])

    def test_supplied_profit_is_ignored_and_input_is_not_modified(self):
        finance = self.load_example("date,revenue,expenses,cash_balance,profit,profit_margin\n2026-01-01,100,20,80,999,999\n")
        self.assertNotIn("profit", finance.columns)
        original = finance.copy(deep=True)
        self.assertEqual(add_profit_columns(finance)["profit"].iloc[0], 80)
        self.assertEqual(summarize_finances(finance)["average_profit_margin"], 80)
        daily_trends(finance)
        monthly_trends(finance)
        pd.testing.assert_frame_equal(finance, original)

    def test_summary_rejects_empty_input(self):
        with self.assertRaisesRegex(ValueError, "empty finance data"):
            summarize_finances(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
