"""Explicit training and forecasting actions; ordinary UI refreshes reuse results."""

import pandas as pd
import streamlit as st

from ai_business_engine.forecasting.service import run_experiment
from ai_business_engine.forecasting.next_day import forecast_next_day
from ai_business_engine.ui.common import table_download


def render(workspace: dict) -> None:
    st.title("Sales & Forecasting")
    if "sales" not in workspace:
        st.info("Upload sales in Data Upload, or select Demonstration.")
        return
    sales = workspace["sales"]
    st.caption(f"{sales.date.min().date()} to {sales.date.max().date()} • {sales.product_id.nunique()} products • {len(sales):,} rows • units sold")
    st.line_chart(sales.groupby("date")["units_sold"].sum().rename("Observed sales"))
    st.caption("Observed sales can understate true demand during stockouts. This MVP has no stockout correction.")
    c1, c2, c3 = st.columns(3)
    prefix = "demo" if workspace["demo"] else "business"
    validation_days = c1.number_input("Validation days", 1, 365, 30, key=f"{prefix}_validation_days")
    test_days = c2.number_input("Test days", 1, 365, 30, key=f"{prefix}_test_days")
    epochs = c3.number_input("Maximum training epochs", 1, 300, 100, key=f"{prefix}_epochs")
    st.caption("Input → 64 → ReLU → 32 → ReLU → 1. MSE, Adam, seed 42, validation early stopping. Results below retain the settings from the last explicit run.")
    if st.button("Train and evaluate baseline + MLP", key="train", type="primary"):
        workspace["runs"] += 1
        workspace.pop("experiment", None)
        workspace.pop("forecasts", None)
        try:
            with st.spinner("Training on historical training rows only..."):
                workspace["experiment"] = run_experiment(sales, validation_days=validation_days,
                                                         test_days=test_days, max_epochs=epochs)
            workspace["model"] = workspace["experiment"].selected_model
        except (ValueError, RuntimeError) as exc:
            st.error(f"Cannot run this experiment: {exc}")
    experiment = workspace.get("experiment")
    if experiment is None:
        st.info("Click Train and evaluate to run the experiment. Refreshing or changing pages never starts training.")
        return
    st.subheader("Held-out comparison")
    ranges = [{"period": name, "start": frame.date.min().date(), "end": frame.date.max().date(), "rows": len(frame)}
              for name, frame in experiment.splits.items()]
    st.dataframe(pd.DataFrame(ranges), hide_index=True)
    st.write(f"Best neural epoch: {experiment.training.best_epoch}. Model selected using validation: {experiment.selected_model}.")
    st.dataframe(experiment.metrics, hide_index=True)
    improvement = experiment.relative_wape_improvement
    st.caption("Test relative WAPE improvement (MLP vs baseline): " + ("undefined" if improvement is None else f"{improvement:.2f}%") + ". Negative means MLP performed worse.")
    st.caption("MAE/RMSE are in units; WAPE is error as a percentage, not guaranteed accuracy. Both models use identical test rows. These are daily updated one-day forecasts using earlier observed sales, not a single 30-day forecast.")
    product = st.selectbox("Product to inspect", sorted(sales.product_id.unique()), key=f"{prefix}_chart_product_{workspace['revisions'].get('sales', 0)}")
    chart = experiment.comparison.loc[experiment.comparison.product_id == product]
    st.line_chart(chart.set_index("date")[["units_sold", "moving_average", "mlp"]])
    table_download(experiment.comparison, "Download held-out predictions", "test_predictions.csv")
    st.subheader("Next unobserved day")
    next_date = sales.date.max() + pd.Timedelta(days=1)
    st.write(f"Forecast date: **{next_date.date()}**. Supply price and promotion for each product on this date in Data Upload.")
    st.caption("The model keeps its training-period normalization and validation-selected weights. It uses the latest seven actual sales days; it does not refit on test data.")
    future = workspace.get("future_inputs")
    if future is None:
        template = pd.DataFrame({"date": str(next_date.date()), "product_id": sorted(sales.product_id.unique()), "price": None, "promotion": None})
        table_download(template, "Download next-day input template", "future_inputs.csv")
        st.info("Fill all prices and promotion flags in the template, then upload it under Data Upload → Future Inputs.")
    else:
        st.dataframe(future, hide_index=True)
        confirmed = st.checkbox("These prices and promotion flags are known or explicit planning assumptions for the forecast date",
                                value=workspace["demo"], key=f"{prefix}_future_confirm_{workspace['revisions'].get('future_inputs', 0)}")
        if st.button("Generate next-day forecasts", key="forecast", disabled=not confirmed):
            workspace.pop("forecasts", None)
            try:
                workspace["forecasts"] = forecast_next_day(sales, future, experiment)
            except ValueError as exc:
                st.error(str(exc))
    if "forecasts" in workspace:
        models = ["moving_average", "mlp"]
        # Keep model selection explicit; never select using the test winner.
        workspace["model"] = st.selectbox("Model for inventory advice", models,
                                         index=models.index(workspace["model"]), key=f"{prefix}_advice_model_{workspace['runs']}")
        st.dataframe(workspace["forecasts"], hide_index=True)
        if workspace["forecasts"]["mlp"].lt(0).any():
            st.warning("The unconstrained MLP produced a negative value. It is shown honestly and blocked from inventory advice for that product; consider the baseline.")
        table_download(workspace["forecasts"], "Download next-day forecasts", "next_day_forecasts.csv")
        st.success("Next-day forecasts are available in Inventory and Overview.")
