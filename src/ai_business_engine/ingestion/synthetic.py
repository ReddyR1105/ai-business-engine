"""Generate a small, repeatable retail dataset for learning."""

from pathlib import Path
from random import Random

import pandas as pd


def generate_sample_sales(path: str | Path, seed: int = 42) -> Path:
    """Save 365 days of sales for two products without overwriting a file."""
    random = Random(seed)
    rows = []
    dates = pd.date_range("2025-01-01", periods=365, freq="D")

    for product_id, base_demand, regular_price in [
        ("PRODUCT_A", 30, 12.0),
        ("PRODUCT_B", 55, 7.5),
    ]:
        for day_number, date in enumerate(dates):
            promotion = int(random.random() < 0.15)
            price = round(regular_price * (0.85 if promotion else 1.0), 2)
            # Weekly patterns, promotions, a small trend, and noise make
            # this more realistic than constant sales, but it is still toy data.
            weekend_lift = 8 if date.dayofweek >= 5 else 0
            demand = (
                base_demand + weekend_lift + 12 * promotion
                + 0.02 * day_number + random.gauss(0, 4)
            )
            rows.append({
                "date": date,
                "product_id": product_id,
                "units_sold": max(0, round(demand)),
                "price": price,
                "promotion": promotion,
            })

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values(["date", "product_id"]).to_csv(
        path, index=False, date_format="%Y-%m-%d", mode="x"
    )
    return path
