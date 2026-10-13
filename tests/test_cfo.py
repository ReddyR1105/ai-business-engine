from io import StringIO
import unittest
import pandas as pd
from ai_business_engine.ingestion.finance import load_finance
from ai_business_engine.decisions.cfo import business_health
from ai_business_engine.decisions.scenarios import operating_scenario, purchase_scenario
from ai_business_engine.ingestion.inventory import load_inventory
from ai_business_engine.inventory.metrics import inventory_advice


class CFOTests(unittest.TestCase):
    def test_grounded_loss_cash_and_no_missing_data_claims(self):
        data = load_finance(StringIO("date,revenue,expenses,cash_balance\n2026-01-01,100,200,50\n2026-01-02,0,10,-20\n"))
        report = business_health(data)
        self.assertIn("-110.00", report["summary"])
        self.assertEqual({row["title"] for row in report["alerts"]}, {"Negative operating surplus", "Negative reported cash", "Shrinking reported cash"})
        self.assertTrue(business_health()["coverage"])
        self.assertEqual(business_health()["alerts"], [])

    def test_month_comparisons_require_complete_coverage(self):
        dates = pd.date_range("2026-01-01", "2026-02-28")
        data = pd.DataFrame({"date": dates, "revenue": 100., "expenses": [50. if d.month == 1 else 80. for d in dates], "cash_balance": 1000.})
        titles = {a["title"] for a in business_health(data)["alerts"]}
        self.assertIn("Rising daily expenses", titles)
        self.assertIn("Falling operating margin", titles)
        self.assertNotIn("Rising daily expenses", {a["title"] for a in business_health(data.iloc[1:])["alerts"]})

    def test_scenarios_are_arithmetic_and_do_not_mutate(self):
        data = load_finance(StringIO("date,revenue,expenses,cash_balance\n2026-01-01,100,60,-10\n"))
        original = data.copy()
        result = operating_scenario(data, 10, -10)
        self.assertAlmostEqual(result["operating_surplus"], 56)
        self.assertIsNone(operating_scenario(data, -100)["operating_margin"])
        self.assertEqual(purchase_scenario(-10, 20)["cash_after_purchase"], -30)
        pd.testing.assert_frame_equal(data, original)
        with self.assertRaises(ValueError):
            operating_scenario(data, -101)
        with self.assertRaises(ValueError):
            purchase_scenario(100, -1)

    def test_purchase_exposure_requires_complete_costs_and_quotes_cash_date(self):
        finance = load_finance(StringIO("date,revenue,expenses,cash_balance\n2025-12-31,100,60,5\n"))
        inventory = load_inventory(StringIO("product_id,current_stock,unit_cost,safety_stock,incoming_stock\nA,0,2,0,0\n"))
        forecast = pd.DataFrame({"date": [pd.Timestamp("2026-01-01")], "product_id": ["A"], "predicted_units_sold": [10.]})
        advice = inventory_advice(inventory, forecast)
        health = business_health(finance, advice)
        exposure = [a for a in health["alerts"] if a["title"] == "Potential inventory cash exposure"]
        self.assertEqual(len(exposure), 1)
        self.assertIn("20.00", exposure[0]["evidence"])
        self.assertIn("2025-12-31", exposure[0]["evidence"])
        inventory["unit_cost"] = float("nan")
        incomplete = business_health(finance, inventory_advice(inventory, forecast))
        self.assertNotIn("Potential inventory cash exposure", {a["title"] for a in incomplete["alerts"]})
        self.assertTrue(any("incomplete" in note for note in incomplete["coverage"]))
