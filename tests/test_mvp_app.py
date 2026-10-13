"""Run the real Streamlit script and verify an end-to-end demo without a browser."""

import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from ai_business_engine.forecasting.service import run_experiment
from ai_business_engine.ui.common import ROOT, DEMO, accept_upload, current_advice, new_workspace


class WorkspaceTests(unittest.TestCase):
    def test_uploads_invalidate_results_and_never_fall_back_to_demo(self):
        workspace = new_workspace()
        self.assertNotIn("sales", workspace)
        accept_upload(workspace, "sales", (DEMO / "sales.csv").read_bytes())
        workspace["experiment"] = "old model"
        workspace["forecasts"] = "old forecast"
        workspace["future_inputs"] = "old inputs"
        accept_upload(workspace, "sales", b"invalid,csv\n1,2\n")
        for key in ("sales", "experiment", "forecasts", "future_inputs"):
            self.assertNotIn(key, workspace)
        self.assertIn("sales", workspace["errors"])
        self.assertFalse(workspace["stock_confirmed"])

    def test_uploaded_dataset_and_future_input_validation(self):
        workspace = new_workspace()
        for kind in ("sales", "finance", "inventory", "future_inputs"):
            accept_upload(workspace, kind, (DEMO / f"{kind}.csv").read_bytes())
            self.assertIn(kind, workspace)
        self.assertFalse(workspace["demo"])
        self.assertFalse(workspace["context_confirmed"])
        self.assertFalse(workspace["stock_confirmed"])
        accept_upload(workspace, "future_inputs", b"date,product_id,price,promotion\n2025-12-31,PRODUCT_A,12,0\n")
        self.assertNotIn("future_inputs", workspace)
        self.assertIn("future_inputs", workspace["errors"])


class DashboardTests(unittest.TestCase):
    def assert_clean(self, app):
        self.assertEqual(len(app.exception), 0, str(app.exception))

    def test_complete_demo_and_refresh_does_not_train(self):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
        self.assert_clean(app)
        app.sidebar.radio(key="page").set_value("Sales").run()
        app.number_input(key="demo_epochs").set_value(3).run()
        with patch("ai_business_engine.ui.sales.run_experiment", wraps=run_experiment) as train:
            app.button(key="train").click().run(timeout=60)
            self.assert_clean(app)
            self.assertEqual(train.call_count, 1)
            app.run()
            self.assertEqual(train.call_count, 1)
            app.button(key="forecast").click().run()
            self.assert_clean(app)
            workspace = app.session_state["workspaces"]["Demonstration"]
            self.assertTrue(workspace["forecasts"].date.eq(pd.Timestamp("2026-01-01")).all())
            self.assertIsNotNone(current_advice(workspace))
            for page in ("Inventory", "Finance", "AI CFO", "Data Upload", "Overview"):
                app.sidebar.radio(key="page").set_value(page).run()
                self.assert_clean(app)
            self.assertEqual(train.call_count, 1)
            app.sidebar.radio(key="source").set_value("My business").run()
            self.assert_clean(app)
            business = app.session_state["workspaces"]["My business"]
            self.assertNotIn("sales", business)
            self.assertNotIn("experiment", business)
            self.assertNotIn("forecasts", business)
            app.sidebar.radio(key="source").set_value("Demonstration").run()
            self.assert_clean(app)
            self.assertIn("forecasts", app.session_state["workspaces"]["Demonstration"])
            self.assertEqual(train.call_count, 1)

    def test_company_uploads_survive_navigation_and_require_confirmations(self):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
        app.sidebar.radio(key="source").set_value("My business").run()
        app.sidebar.radio(key="page").set_value("Data Upload").run()
        app.checkbox(key="business_context").check().run()
        for kind in ("sales", "finance", "inventory", "future_inputs"):
            app.file_uploader(key=f"upload_{kind}_0").set_value((f"{kind}.csv", (DEMO / f"{kind}.csv").read_bytes(), "text/csv")).run()
            self.assert_clean(app)
        app.sidebar.radio(key="page").set_value("Sales").run()
        app.number_input(key="business_epochs").set_value(2).run()
        app.button(key="train").click().run(timeout=60)
        self.assert_clean(app)
        self.assertTrue(app.button(key="forecast").disabled)
        app.checkbox(key="business_future_confirm_1").check().run()
        app.button(key="forecast").click().run()
        workspace = app.session_state["workspaces"]["My business"]
        self.assertIsNone(current_advice(workspace))
        app.sidebar.radio(key="page").set_value("Inventory").run()
        app.date_input(key="business_1_1_stock_date").set_value(pd.Timestamp("2025-12-31").date()).run()
        app.checkbox(key="business_1_1_stock_confirm").check().run()
        self.assert_clean(app)
        self.assertIsNotNone(current_advice(app.session_state["workspaces"]["My business"]))
        app.sidebar.radio(key="page").set_value("Data Upload").run()
        self.assert_clean(app)
        workspace = app.session_state["workspaces"]["My business"]
        for kind in ("sales", "finance", "inventory", "future_inputs", "forecasts"):
            self.assertIn(kind, workspace)
        app.file_uploader(key="upload_inventory_0").set_value(("bad.csv", b"product_id,current_stock\nA,-1\n", "text/csv")).run()
        self.assert_clean(app)
        self.assertNotIn("inventory", app.session_state["workspaces"]["My business"])
        self.assertTrue(app.error)


if __name__ == "__main__":
    unittest.main()
