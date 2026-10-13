"""Train a small CPU network and choose its weights using validation MSE."""

from copy import deepcopy
from dataclasses import dataclass
import random

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ai_business_engine.models.neural.mlp import DemandMLP


@dataclass
class TrainingResult:
    """Keep the selected model together with a readable training history."""

    model: DemandMLP
    history: list[dict[str, float]]
    best_epoch: int
    best_validation_mse: float


def set_seed(seed: int) -> None:
    """Repeat runs on the same CPU/software environment as closely as possible."""
    random.seed(seed)
    torch.manual_seed(seed)
    # CPU and one thread keep this tiny example simple and repeatable. This is
    # not a promise of identical results across all PyTorch versions/hardware.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def train_mlp(
    train_inputs: torch.Tensor,
    train_targets: torch.Tensor,
    validation_inputs: torch.Tensor,
    validation_targets: torch.Tensor,
    *,
    seed: int = 42,
    max_epochs: int = 300,
    patience: int = 30,
    batch_size: int = 64,
    learning_rate: float = 0.001,
) -> TrainingResult:
    """Fit training rows only; validation selects when to stop and which weights to keep.

    Inputs must be finite CPU float32 tensors with shape [rows, features].
    Targets must have shape [rows, 1] and remain in original sales units.
    There is intentionally no test-data argument to this training function.
    """
    if max_epochs < 1 or patience < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("Epochs, patience, batch size, and learning rate must be positive.")
    for inputs, targets in [
        (train_inputs, train_targets), (validation_inputs, validation_targets)
    ]:
        if inputs.ndim != 2 or len(inputs) == 0 or inputs.shape[1] == 0:
            raise ValueError("Inputs must have shape [nonzero rows, nonzero features].")
        # Matching [rows, 1] shapes prevents accidental broadcasting in MSELoss.
        if targets.shape != (len(inputs), 1):
            raise ValueError("Targets must have shape [rows, 1].")
        for tensor in (inputs, targets):
            if tensor.device.type != "cpu" or tensor.dtype != torch.float32:
                raise ValueError("This beginner experiment uses CPU float32 tensors.")
            if not torch.isfinite(tensor).all():
                raise ValueError("Training and validation tensors must be finite.")
    if train_inputs.shape[1] != validation_inputs.shape[1]:
        raise ValueError("Training and validation must have the same feature columns.")

    # Seed BEFORE creating the model, because its initial weights are random.
    set_seed(seed)
    model = DemandMLP(input_size=train_inputs.shape[1])
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # TensorDataset keeps each feature row paired with its target. Batches are
    # small groups of training rows used for one weight update. No random split
    # or shuffling is used; the caller supplies rows in chronological order.
    batches = DataLoader(
        TensorDataset(train_inputs, train_targets), batch_size=batch_size, shuffle=False
    )
    history = []
    best_validation_mse = float("inf")
    best_weights = None
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_training_loss = 0.0
        for batch_inputs, batch_targets in batches:
            optimizer.zero_grad()  # Clear derivatives left by the previous batch.
            predictions = model(batch_inputs)  # Forward pass: calculate outputs.
            loss = loss_function(predictions, batch_targets)
            if not torch.isfinite(loss):
                raise ValueError("Training loss became nonfinite.")
            loss.backward()  # Backpropagation: calculate derivatives of the loss.
            optimizer.step()  # Adam uses those derivatives to update the weights.
            total_training_loss += loss.item() * len(batch_inputs)

        # Validation checks generalization to later dates. It never updates weights.
        model.eval()
        with torch.no_grad():
            validation_mse = loss_function(model(validation_inputs), validation_targets).item()
        if not torch.isfinite(torch.tensor(validation_mse)):
            raise ValueError("Validation loss became nonfinite.")
        history.append({
            "train_mse": total_training_loss / len(train_inputs),
            "validation_mse": validation_mse,
        })

        if validation_mse < best_validation_mse:
            best_validation_mse = validation_mse
            best_epoch = epoch
            # A deep copy freezes this snapshot. A reference would keep changing
            # as later optimizer steps modify the live model's weights.
            best_weights = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    # The last epoch is not necessarily the best. Always restore the selected
    # snapshot, including when training reaches max_epochs without stopping early.
    model.load_state_dict(best_weights)
    model.eval()
    return TrainingResult(model, history, best_epoch, best_validation_mse)
