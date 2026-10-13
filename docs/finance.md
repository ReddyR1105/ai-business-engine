# Basic company financial tracking

This MVP accepts a local CSV for one company in one currency. It validates the
records, calculates profit and summary metrics, and returns daily/monthly pandas
tables used by the local Streamlit dashboard. It does not use or change forecasting models.

The UI calls revenue minus the supplied expenses **operating surplus**, and its
ratio to revenue **operating margin**. Internal `profit` names are preserved for
compatibility. These figures are not audited net profit: omitted expenses,
debts, taxes, receivables, and obligations cannot be inferred from this CSV.

## CSV schema

Use one row per reported day. Revenue and expenses are totals for that day,
not cumulative balances or transactions. Cash and inventory are closing balance
snapshots. Use plain numbers without currency symbols or thousands separators.

| Column | Required | Meaning and validation |
|---|---|---|
| date | Yes | A real calendar date in YYYY-MM-DD format; no duplicates. |
| revenue | Yes | Daily revenue, finite and at least zero. |
| expenses | Yes | Daily expenses, finite and at least zero. |
| cash_balance | Yes | Closing cash balance; finite and allowed to be negative. |
| inventory_value | No | Closing inventory value; finite and nonnegative when known. Blanks mean unknown. |

The entire inventory column may be omitted. Do not supply profit or profit_margin:
we calculate both. Extra columns are ignored, including any supplied profit or
margin columns. Empty files, missing required columns/values, invalid dates,
duplicate dates, nonnumeric amounts, and infinities produce explanatory errors.
The original file is never changed.

Example with optional inventory:

```csv
date,revenue,expenses,cash_balance,inventory_value
2026-01-01,1000.00,700.00,5000.00,2000.00
2026-01-02,0.00,100.00,4900.00,
2026-02-01,1500.00,900.00,5500.00,1800.00
```

Without inventory, the header is exactly:

```csv
date,revenue,expenses,cash_balance
```

Missing days are allowed. They remain unreported, not automatically filled with
zeros. Therefore totals and monthly tables cover only the rows supplied. Upload
all reported days needed for your comparison; incomplete months are not projected
to full months. Rows are sorted by date, not by their position in the CSV.

## Calculations

- Daily profit = revenue - expenses. A loss is a negative profit.
- Daily profit margin = profit / revenue * 100.
- When revenue is zero, margin is undefined (`NaN` in tables). Profit is still
  calculated, so a day with no revenue and 100 expenses has profit -100.
- Total revenue, expenses, and profit are sums of their daily values.
- Overall operating margin is total profit / total revenue * 100, or `None`
  when total revenue is zero. This is the main dashboard margin.
- Average profit margin is the arithmetic mean of defined daily margins. Days
  with zero revenue are excluded from this average, but their expenses/losses
  remain included in financial totals. If no margin is defined, the summary
  returns `None` (suitable for JSON null), not zero.
- Latest cash balance is the balance on the latest recorded date, not the sum
  of balances. Its date is returned as latest_cash_balance_date.
- If inventory is present, latest_inventory_value is the latest nonmissing
  inventory snapshot. latest_inventory_value_date makes its age visible. If all
  inventory values are blank, both are `None`; if the column is absent, neither
  key is returned. Missing snapshots are not filled in the daily table.

For the example, daily profits are 300, -100, and 600. Margins are 30%, undefined,
and 40%. Total revenue is 2500, total expenses 1700, total profit 800, latest cash
5500, average daily margin 35%, and latest inventory 1800.

The average daily margin (35%) is different from total profit / total revenue
(32%). Both descriptions use different weights; the requested average is the
daily arithmetic average. It is not a substitute for reviewing total profit.

## Trend tables

daily_trends returns the original validated fields plus profit and profit_margin,
sorted by date. This supplies revenue, expense, profit, and cash-balance trends.

monthly_trends returns month, revenue, expenses, profit, profit_margin,
cash_balance, and cash_balance_date. Month is a month-start timestamp identifying
the bucket, not a claim that its cash balance was observed on that date.
Revenue and expenses are summed; profit is their difference. Monthly margin is
calculated from monthly totals, not by averaging daily margins. Cash is the last
recorded balance within that month, with its actual observation date preserved.
Months with no records do not appear. Inventory snapshots remain in daily_trends;
inventory is never summed into a monthly total.

For the example, January has revenue 1000, expenses 800, profit 200, margin 20%,
and last recorded cash 4900 on January 2. February has revenue 1500, expenses 900,
profit 600, margin 40%, and last recorded cash 5500 on February 1.

## Using the backend

After installing the project, call these functions from Python:

```python
from ai_business_engine.ingestion.finance import load_finance
from ai_business_engine.finance.metrics import summarize_finances
from ai_business_engine.finance.trends import daily_trends, monthly_trends

finance = load_finance("data/raw/company_finance.csv")
summary = summarize_finances(finance)
daily = daily_trends(finance)
monthly = monthly_trends(finance)
```

The functions return data without printing, saving files, or making network
requests. Metrics/trend functions expect validated input from load_finance.
Money uses ordinary floating-point numbers for this reporting MVP; formatting
to two decimal places belongs at display time. This is not an accounting ledger
or an implementation of bank reconciliation, taxes, or payroll.

The finance calculation package adds no dependencies, authentication, bank connection,
or external accounting integration. Streamlit presentation is in `ui/finance.py`.
Automated tests use temporary example CSVs:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
