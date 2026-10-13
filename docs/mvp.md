# Local MVP: Business Operating Platform + Virtual CFO-style Advisor

Target demo: October 18, 2026. This is a local, single-business reporting and
planning tool. Python calculations supply every metric and advisory observation.
There is no LLM, external API, accounting integration, or automated business action.

## Windows setup and launch

Run in PowerShell from the repository root:

```powershell
cd D:\ai-business-engine
# Only if no environment exists yet:
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open http://127.0.0.1:8501 and leave the terminal running. Stop with Ctrl+C.
Use another port if 8501 is occupied. No PowerShell activation-policy changes
are needed because commands use the environment's Python directly. Dependencies
need an internet connection for installation; the dashboard needs no external
data services once installed. Install requires compatible Python/PyTorch wheels;
the implementation was checked on Windows with Python 3.14, CPU PyTorch and pandas.

## Architecture and file responsibilities

| Files | Responsibility |
|---|---|
| `streamlit_app.py` | Entry point, section navigation, separate demo/business session workspaces |
| `ingestion/sales.py`, `finance.py`, `inventory.py` | CSV validation; accept file paths or uploaded file-like streams |
| `features/`, `models/`, `training/`, `evaluation/` | Existing past-only features, unchanged MLP architecture/baseline, chronological training, metrics |
| `forecasting/service.py` | Explicit experiment, train-only preprocessing, validation selection, shared test comparison |
| `forecasting/next_day.py` | Latest observed day + 1, requiring known/planned future inputs |
| `finance/metrics.py`, `finance/trends.py` | Revenue/expense flows, operating surplus, margins, dated cash snapshots |
| `inventory/metrics.py` | Product joins, one-day shortfalls, complete/partial purchase-cost summaries |
| `decisions/cfo.py`, `decisions/scenarios.py` | Explainable rules, evidence, hypothetical operating/cash changes |
| `ui/common.py` | Workspace state, upload invalidation, reusable presentation helpers |
| `ui/overview.py`, `sales.py`, `inventory.py`, `finance.py`, `advisor.py`, `data.py` | The six dashboard sections; call calculation services |
| `data/demo/*.csv` | Four consistent, clearly synthetic examples, also downloadable as templates |
| `tests/test_inventory_pipeline.py`, `test_cfo.py` | Calculation, validation, risk-rule and scenario tests |
| `tests/test_forecasting_service.py`, `test_next_day_forecast.py` | Chronology, test isolation, shared metrics, genuine future dates and input checks |
| `tests/test_mvp_app.py` | Actual Streamlit script, full demo navigation, explicit training, source isolation, upload invalidation |

Paths above are relative to `src/ai_business_engine/` unless starting with
`tests/`, `data/`, or naming the root app. The existing synthetic CLIs and M5
adapter remain usable. No model architecture or baseline formula was changed.

```mermaid
flowchart LR
    CSV[Demo or company CSVs] --> V[Ingestion and validation]
    V --> F[Historical forecasting experiment]
    F --> N[Next-day forecast + supplied future inputs]
    V --> M[Finance calculations]
    V --> I[Inventory calculations]
    N --> I
    M --> C[CFO rules and scenarios]
    I --> C
    F --> UI[Streamlit dashboard]
    N --> UI
    M --> UI
    I --> UI
    C --> UI
```

## CSV formats

All files use a header, comma separators, ISO dates, plain numeric amounts,
one company, one currency, and consistent product unit definitions. The app
does not convert currencies or reconcile different businesses. IDs match exactly.
Limit uploads to 10 MB. Do not include confidential fields the MVP does not need.

**Sales**: daily observations per product; genuine zeros must be present.
Dates must be consecutive within each product. Missing days are rejected rather
than invented. Dates and IDs must be valid, sales nonnegative, price positive,
promotion 0 or 1, and product/date combinations unique.

```csv
date,product_id,units_sold,price,promotion
2025-12-30,PRODUCT_A,38,12,0
2025-12-31,PRODUCT_A,42,12,0
```

This tiny snippet illustrates the format; training requires more history. With
default 30-day validation and test periods, each product should have at least
68 consecutive days (seven warm-up days, training, validation, test). More
history is strongly preferable. Every product must occur in training. To
generate next-day forecasts all products must end on the same observed date.

**Future inputs**: exactly one row for every sales product, for latest date + 1.
Do not supply a made-up target. You explicitly confirm the planned/known price
and promotion before generating predictions. Sales provides a blank template.

```csv
date,product_id,price,promotion
2026-01-01,PRODUCT_A,12,0
2026-01-01,PRODUCT_B,7.5,0
```

**Inventory**: one snapshot per product. `product_id,current_stock` are required.
Optional columns are `unit_cost,safety_stock,incoming_stock`; all provided values
must be finite and nonnegative. Missing optional values mean unknown. You may
explicitly assume missing safety/incoming stock is zero; unit costs are never
invented. Confirm the closing-stock date is the day before the forecast and
incoming stock will arrive before forecast-day sales. Unmatched IDs stay visible.

```csv
product_id,current_stock,unit_cost,safety_stock,incoming_stock
PRODUCT_A,10,7.8,5,0
PRODUCT_B,45,4.875,8,5
```

- Estimated next-day shortage = max(0, forecast − current stock − incoming stock).
- Advisory shortfall = max(0, forecast + safety stock − current stock − incoming stock).
- Estimated purchase cost = shortfall × unit cost. A zero shortfall costs zero.
- A complete total is unavailable if any product is unmatched, has unusable
  forecast/buffer inputs, or has a positive shortfall without a known unit cost.
  The known subtotal is explicitly labeled, never passed off as the full budget.

**Finance**: one row per reported day. Revenue and expenses are daily totals,
not cumulative totals; cash is the closing balance. Negative cash is allowed.
Missing required values, bad dates, duplicate dates, negative revenue/expenses,
and nonfinite numbers are rejected. Optional `inventory_value` is a snapshot.

```csv
date,revenue,expenses,cash_balance
2026-01-01,1000,700,5000
2026-01-02,0,100,4900
2026-01-03,1200,800,5300
```

Operating surplus = revenue − supplied expenses. Operating margin = surplus /
revenue × 100; zero-revenue margins are undefined. Overall margin uses totals;
average daily margin gives equal weight to each defined daily margin. Monthly
flows are summed; cash is never summed. See [finance.md](finance.md) for details.

## Forecast evaluation and next-day assumptions

- Default splits are chronological: last 30 days test, preceding 30 validation,
  all earlier usable rows training. Seven initial lag warm-up rows per product
  are excluded. Splits use shared calendar cutoffs across products.
- Scaling and product categories are fitted only to training rows. MSE/Adam,
  seed 42, and validation early stopping reuse the existing training code.
  The dashboard defaults to 100 epochs with patience 15; synthetic CLI defaults
  remain unchanged. Changing controls takes effect only on the next button run.
- Validation selects the default model using WAPE (MAE if WAPE undefined).
  Test rows are not used for training, early stopping or default model selection.
  Baseline and MLP test predictions use exactly the same rows.
- Relative WAPE improvement = 100 × (baseline WAPE − MLP WAPE) / baseline WAPE.
  It is undefined for zero/undefined baseline WAPE. Negative means MLP is worse.
  Neither WAPE nor 1 − WAPE is a guaranteed future accuracy percentage.
- Historical results assume price and promotion were known ahead of each
  forecast date. Lags use only older actual sales, including earlier test days
  as they become observed. This is daily one-day forecasting, not a whole-period
  forecast issued on the first test day.
- Genuine future forecasts use the latest seven observed days and explicit
  next-day price/promotion inputs. No test refit occurs. The baseline ignores
  price/promotion by design; both estimates are displayed together.
- The MLP is unconstrained and can produce negative predictions. These are
  shown without hiding or clipping them and blocked from inventory advice for
  affected products. You may explicitly select the nonnegative baseline.
- Sales may understate true demand in stockouts. No stockout adjustment,
  forecast intervals, order pack rounding, supplier lead times, or multi-day
  forecasts are implemented. Fractional estimates are expected quantities.

## CFO rules and scenarios

Every alert includes its severity, evidence, and a possible review action.
Rules flag negative reported operating surplus, negative latest cash, declining
first-to-last cash, positive stock shortfalls, and complete advisory purchase
cost exceeding reported cash. To avoid comparing a partial month against a full
one, expense/margin trend alerts compare two consecutive fully reported months:
average daily expenses rising more than 10%, or operating margin falling more
than five percentage points. These thresholds are simple rules, not learned risk
scores. No alert does not imply that the company is financially healthy.

Company/currency confirmation is required before connecting inventory and cash.
Dates are shown because stock and cash snapshots may differ. A cost-versus-cash
comparison excludes unknown obligations and is not an available-to-spend estimate.

Sliders apply assumed revenue/expense changes to the reported period (including
+10% and −10%). They do not forecast receipts or cash. The purchase scenario
subtracts an assumed immediate full payment from the latest reported cash. It
does not also subtract that payment as an operating expense. Underlying records
stay unchanged. There are no actions to execute a transaction or modify accounts.

## Demo consistency and privacy

`sales.csv` contains 730 rows, two products, and 365 days in 2025 (seed 42).
Demo finance revenue is the sum of product sales × price on each date. Synthetic
expenses are rounded `0.65 × revenue + 280`; synthetic cash starts at 5,000 and
changes by revenue minus expenses, assuming immediate settlement and no other
cash movements. These are disclosed toy assumptions, not inferred real accounts.
The 2025-12-31 stock snapshot and 2026-01-01 future inputs use the same two IDs.
Demo currency is USD. Company data is never auto-filled from these examples.

Session state stores the trained model, results and data separately for demo and
business. Replacing sales invalidates the model, forecast and future-input data;
replacing future inputs invalidates predictions; replacing stock clears its
confirmation. Invalid uploads remove the affected old data/results and show an
error. Accepted data remains while navigating pages. The Remove loaded data
button discards a file; clearing a file chooser alone does not discard it.

The MVP has no authentication or persistent customer storage. Run on loopback
only, not a public host. Do not use this as a secure multi-user deployment.
No uploads are sent to an LLM or external integration. Model objects and data
remain session memory; explicit CSV download buttons export only at your request.

## Tests and optional M5

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests cover existing synthetic, neural, M5-fixture and finance behavior,
inventory joins/assumptions, scenario arithmetic, chronology/leakage, future
inputs, source isolation, and a Streamlit `AppTest` demonstration. AppTest renders
the actual app script and interacts with widgets; it is not a pixel-level browser
test. See the [official AppTest documentation](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest).

M5 remains optional and manual: [m5.md](m5.md). No M5 files are downloaded on app
startup or during tests; M5 tests use artificial fixtures. The real benchmark
has not been run as part of this MVP implementation.

## One-minute demo walkthrough

Pre-run the demo's Sales training and Generate next-day forecasts buttons so
training time does not consume the presentation.

1. **0–10 seconds, Overview:** “These labeled synthetic records bring sales,
   operating results and cash together. Cash is a dated balance, not a sum.”
2. **10–25 seconds, Sales:** “We compare a moving average with a small neural
   network on held-out dates. This next-day estimate goes beyond the last
   observed sale and uses explicit planned prices.”
3. **25–40 seconds, Inventory:** “Matching product IDs and dated stock turn that
   forecast into a one-day advisory shortfall and estimated purchase cost.”
4. **40–55 seconds, AI CFO:** “Each observation has numerical evidence. Adjust
   revenue or expenses by ten percent, or examine an assumed cash purchase,
   without changing the original records.”
5. **55–60 seconds, Data Upload:** “Start with simple CSVs. No bank connection
   or account is required. These are planning aids, not automated decisions.”

## Short owner-facing pitch

“Understand your business. Predict what's next. Know what to consider. Our
platform connects your sales, stock and financial records in one place, compares
simple demand forecasts, and explains which cash and inventory issues deserve
attention. Start with CSVs, explore scenarios, and keep control of every decision.”

## Deliberate MVP limitations and next steps

This is a small local demonstration and advisory tool, not production accounting,
a CFO replacement or a validated guarantee of demand accuracy. It has no live
data integrations, authentication, persistence, tax/payroll, audited profitability,
real cash-flow forecast, arbitrary-question chatbot, or purchasing automation.
Large datasets/product vocabularies require further scaling work. Float arithmetic
is suitable for this reporting demo, not an accounting ledger. Browser refresh
may end a session. Repeated manual test-set comparisons can bias conclusions;
keep a new untouched test period for later changes.

After the core MVP: broader real benchmarks and rolling backtests; validation-led
model alternatives; uncertainty; real payables/receivables and cash forecasting;
lead-time planning; optional grounded LLM with privacy controls; integrations;
then deployment/authentication/business isolation and customer pilots. These
remain future scope through November.
