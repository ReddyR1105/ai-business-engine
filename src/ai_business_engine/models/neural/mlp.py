"""A small feed-forward network for predicting one day's units sold."""

import torch
from torch import nn


class DemandMLP(nn.Module):
    """Map one row of encoded features to one numerical demand prediction."""

    def __init__(self, input_size: int) -> None:
        # Register this object as a PyTorch model so its weights can be trained.
        super().__init__()
        if input_size < 1:
            raise ValueError("The network needs at least one input feature.")
        self.layers = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Each Linear layer learns weights and biases. ReLU replaces negative
        # intermediate values with zero, allowing nonlinear relationships.
        # No final activation: this is regression, not class probabilities.
        # Shape: [batch_size, input_size] -> [batch_size, 1].
        return self.layers(inputs)


def predict(model: DemandMLP, inputs: torch.Tensor) -> torch.Tensor:
    """Return one unrounded prediction per row, shaped [number of rows]."""
    model.eval()
    # Inference does not need derivatives, so avoid tracking a gradient graph.
    with torch.no_grad():
        return model(inputs).squeeze(1)
