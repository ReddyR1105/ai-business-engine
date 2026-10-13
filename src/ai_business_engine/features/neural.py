"""Convert historical features into numerical inputs for the neural network."""

import pandas as pd
import torch


# These columns have numerical magnitudes that benefit from standardization.
# Product IDs and weekdays are categories; promotion is already a binary flag.
CONTINUOUS_FEATURES = ["sales_lag_1", "sales_lag_7", "rolling_mean_7", "price"]


class NeuralPreprocessor:
    """Learn scaling and product categories from training rows only.

    Call fit(train) once, then transform(train), transform(validation), and
    transform(test). Transform never updates the learned statistics.
    """

    def __init__(self, include_promotion: bool = True) -> None:
        # Synthetic data has a promotion flag; M5 does not. Default True keeps
        # the existing synthetic inputs and their column order unchanged.
        self.include_promotion = include_promotion
        self.means: pd.Series | None = None
        self.scales: pd.Series | None = None
        self.products: list[str] = []

    def fit(self, train: pd.DataFrame) -> "NeuralPreprocessor":
        if train.empty:
            raise ValueError("Preprocessing needs nonempty training data.")
        continuous = train[CONTINUOUS_FEATURES].astype(float)
        if not torch.isfinite(torch.tensor(continuous.to_numpy())).all():
            raise ValueError("Continuous training features must be finite.")
        if train["product_id"].isna().any():
            raise ValueError("Training product IDs must not be missing.")

        self.means = continuous.mean()
        # Standardization: (value - training mean) / training standard deviation.
        # ddof=0 uses the population standard deviation. A constant column has
        # standard deviation zero; divide by 1 instead to avoid division by zero.
        self.scales = continuous.std(ddof=0).replace(0, 1.0)
        self.products = sorted(train["product_id"].unique().tolist())
        return self

    def transform(self, frame: pd.DataFrame) -> torch.Tensor:
        """Return float32 inputs shaped [number of rows, number of features]."""
        if self.means is None or self.scales is None:
            raise ValueError("Call fit on training data before transform.")
        if not frame["product_id"].isin(self.products).all():
            # Silently assigning a new ID an old product's number is misleading.
            # Supporting unseen products is a separate, later modeling choice.
            raise ValueError("Found a product absent from the training data.")
        if self.include_promotion and not frame["promotion"].isin([0, 1]).all():
            raise ValueError("Promotion must be 0 or 1.")

        encoded = (frame[CONTINUOUS_FEATURES].astype(float) - self.means) / self.scales
        encoded = encoded.copy()
        if self.include_promotion:
            encoded["promotion"] = frame["promotion"].astype(float)

        # Calendar information is known at forecast time. Fixed weekday columns
        # need no fitting: Monday=0 through Sunday=6, regardless of the split.
        day_of_week = frame["date"].dt.dayofweek
        if day_of_week.isna().any():
            raise ValueError("Dates must not be missing.")
        for day in range(7):
            encoded[f"day_of_week_{day}"] = (day_of_week == day).astype(float)

        # One-hot encoding gives each product a separate 0/1 column. This avoids
        # suggesting that product B is numerically larger than product A.
        # Training categories fix both the column count and column order.
        for product in self.products:
            encoded[f"product_id_{product}"] = (frame["product_id"] == product).astype(float)

        # PyTorch layers expect tensors. float32 is its usual neural-network dtype.
        inputs = torch.tensor(encoded.to_numpy(dtype="float32"), dtype=torch.float32)
        if not torch.isfinite(inputs).all():
            raise ValueError("Neural inputs must contain only finite numbers.")
        return inputs
