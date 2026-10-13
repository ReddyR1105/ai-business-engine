from io import StringIO
import unittest

import pandas as pd

from ai_business_engine.ingestion.inventory import load_inventory
from ai_business_engine.ingestion.sales import load_sales
from ai_business_engine.ingestion.finance import load_finance
from ai_business_engine.finance.metrics import summarize_finances
from ai_business_engine.inventory.metrics import inventory_advice, purchase_summary


class InventoryTests(unittest.TestCase):
    def forecasts(self, value=10):
        return pd.DataFrame({"product_id": ["A"], "date": pd.to_datetime(["2026-01-02"]), "predicted_units_sold": [value]})

    def test_formula_and_unknown_cost(self):
        data = load_inventory(StringIO("product_id,current_stock,safety_stock,incoming_stock,unit_cost\nA,4,3,2,5\n"))
        result = inventory_advice(data, self.forecasts())
        self.assertEqual(result.iloc[0]["estimated_next_day_shortage"], 4)
        self.assertEqual(result.iloc[0]["advisory_shortfall"], 7)
        self.assertEqual(purchase_summary(result)["total_purchase_cost"], 35)
        data["unit_cost"] = float("nan")
        self.assertIsNone(purchase_summary(inventory_advice(data, self.forecasts()))["total_purchase_cost"])

    def test_missing_buffers_require_explicit_assumption(self):
        data = load_inventory(StringIO("product_id,current_stock\nA,4\n"))
        self.assertTrue(pd.isna(inventory_advice(data, self.forecasts()).iloc[0]["advisory_shortfall"]))
        result = inventory_advice(data, self.forecasts(), assume_zero_buffers=True)
        self.assertEqual(result.iloc[0]["advisory_shortfall"], 6)
        self.assertIn("assumed zero", result.iloc[0]["assumptions"])

    def test_unmatched_and_negative_forecasts_are_not_advice(self):
        data = load_inventory(StringIO("product_id,current_stock,safety_stock,incoming_stock\nA,4,0,0\nB,5,0,0\n"))
        result = inventory_advice(data, self.forecasts(-1))
        self.assertTrue(result["advisory_shortfall"].isna().all())
        self.assertIsNone(purchase_summary(result)["total_purchase_cost"])

    def test_invalid_inventory(self):
        for text in ["product_id,current_stock\nA,-1\n", "product_id,current_stock\nA,inf\n", "product_id,current_stock\nA,\n", "product_id,current_stock\nA,1\nA,2\n", "", "product_id\nA\n"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                load_inventory(StringIO(text))

    def test_uploaded_buffers_and_overall_margin(self):
        sales = load_sales(StringIO("date,product_id,units_sold,price,promotion\n2026-01-01,A,1,2,0\n"))
        self.assertEqual(len(sales), 1)
        finance = load_finance(StringIO("date,revenue,expenses,cash_balance\n2026-01-01,100,0,100\n2026-01-02,900,900,-5\n"))
        self.assertEqual(summarize_finances(finance)["operating_margin"], 10)
        self.assertEqual(summarize_finances(finance)["average_profit_margin"], 50)
