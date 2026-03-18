"""
Linear Regression on California Housing Dataset

This script implements a linear regression model trained on the California
Housing dataset and compares its performance to a Normal Equation baseline
on the same data.

h_theta(X) = X @ theta + bias
Cost: J(theta) = (1/2N) * ||y - h_theta(X)||^2
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Constants
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.001
VAL_SPLIT = 0.2


def get_task_metadata():
    """Return task metadata."""
    return {
        "task_name": "linreg_california_housing",
        "description": "Linear Regression on California Housing dataset compared to Normal Equation baseline",
        "dataset": "sklearn California Housing",
        "val_split": VAL_SPLIT,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
    }


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device():
    """Get device (CUDA if available, else CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dataloaders(val_split=VAL_SPLIT, batch_size=BATCH_SIZE):
    """Load California Housing dataset and create dataloaders."""
    housing = fetch_california_housing()
    X, y = housing.data, housing.target.astype(np.float32)

    # Standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)
    y = y.reshape(-1, 1)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_split, random_state=42
    )

    train_tensor_X = torch.FloatTensor(X_train)
    train_tensor_y = torch.FloatTensor(y_train)
    val_tensor_X = torch.FloatTensor(X_val)
    val_tensor_y = torch.FloatTensor(y_val)

    train_dataset = TensorDataset(train_tensor_X, train_tensor_y)
    val_dataset = TensorDataset(val_tensor_X, val_tensor_y)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, X_train, y_train, X_val, y_val


class LinearRegression(nn.Module):
    """Simple linear regression model using a single linear layer."""

    def __init__(self, input_dim):
        super(LinearRegression, self).__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)


def build_model(input_dim=8, device=None):
    """Build and return the linear regression model."""
    if device is None:
        device = get_device()

    model = LinearRegression(input_dim)
    model = model.to(device)

    return model


def train(model, train_loader, val_loader, epochs=EPOCHS, lr=LEARNING_RATE, device=None):
    """Train the linear regression model."""
    if device is None:
        device = get_device()

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)
        train_losses.append(train_loss)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()

        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        # Print progress every 20 epochs
        if (epoch + 1) % 20 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    return train_losses, val_losses


def evaluate(model, data_loader, device=None):
    """Evaluate the model and compute metrics."""
    if device is None:
        device = get_device()

    model.eval()
    all_outputs = []
    all_targets = []

    with torch.no_grad():
        for batch_X, batch_y in data_loader:
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            all_outputs.append(outputs.cpu())
            all_targets.append(batch_y)

    # Concatenate all batches
    outputs = torch.cat(all_outputs).numpy()
    targets = torch.cat(all_targets).numpy()

    # Compute metrics
    mse = mean_squared_error(targets, outputs)
    r2 = r2_score(targets, outputs)
    rmse = float(np.sqrt(mse))

    return {
        "mse": float(mse),
        "rmse": rmse,
        "r2": float(r2),
        "outputs": outputs,
        "targets": targets
    }


def predict(model, X_data, device=None):
    """Get predictions for input data."""
    if device is None:
        device = get_device()

    model.eval()
    X_tensor = torch.FloatTensor(X_data).to(device)

    with torch.no_grad():
        outputs = model(X_tensor)

    return outputs.cpu().numpy()


def compute_normal_equation_predictions(X_train, y_train, X_val):
    """Compute Normal Equation baseline predictions for comparison.

    Normal Equation: theta = (X^T X)^{-1} X^T y
    Adds bias column manually.
    """
    # Add bias column
    ones_train = np.ones((X_train.shape[0], 1), dtype=np.float32)
    ones_val = np.ones((X_val.shape[0], 1), dtype=np.float32)
    X_train_b = np.hstack([ones_train, X_train])
    X_val_b = np.hstack([ones_val, X_val])

    # Normal equation
    theta = np.linalg.pinv(X_train_b.T @ X_train_b) @ X_train_b.T @ y_train
    y_pred = X_val_b @ theta

    return y_pred


def save_artifacts(model, train_losses, val_losses, train_metrics, val_metrics,
                   normal_eq_predictions, output_dir="output"):
    """Save model artifacts and metrics."""
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Save model
    model_path = os.path.join(output_dir, "linreg_housing_model.pth")
    torch.save(model.state_dict(), model_path)

    # Save training history
    history = {
        "train_losses": [float(x) for x in train_losses],
        "val_losses": [float(x) for x in val_losses]
    }
    history_path = os.path.join(output_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    # Save metrics
    ne_mse = float(mean_squared_error(val_metrics["targets"], normal_eq_predictions))
    ne_r2 = float(r2_score(val_metrics["targets"], normal_eq_predictions))
    metrics = {
        "train_metrics": {
            "mse": float(train_metrics["mse"]),
            "rmse": float(train_metrics["rmse"]),
            "r2": float(train_metrics["r2"])
        },
        "val_metrics": {
            "mse": float(val_metrics["mse"]),
            "rmse": float(val_metrics["rmse"]),
            "r2": float(val_metrics["r2"])
        },
        "normal_equation_metrics": {
            "mse": ne_mse,
            "rmse": float(np.sqrt(ne_mse)),
            "r2": ne_r2
        }
    }
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Artifacts saved to {output_dir}")


def main():
    """Main function to run the California Housing linear regression task."""
    print("=" * 60)
    print("Linear Regression — California Housing Dataset")
    print("=" * 60)

    # Get device
    device = get_device()
    print(f"Using device: {device}")

    # Create dataloaders
    print("\nLoading dataset and creating dataloaders...")
    train_loader, val_loader, X_train, y_train, X_val, y_val = make_dataloaders()
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Input features: {X_train.shape[1]}")

    # Build model
    print("\nBuilding model...")
    model = build_model(input_dim=X_train.shape[1], device=device)
    print(f"Model architecture: {model}")

    # Train model
    print("\nTraining model...")
    train_losses, val_losses = train(model, train_loader, val_loader, device=device)

    # Evaluate on training set
    print("\nEvaluating on training set...")
    train_metrics = evaluate(model, train_loader, device=device)
    print(f"Train Metrics:")
    print(f"  MSE:  {train_metrics['mse']:.4f}")
    print(f"  RMSE: {train_metrics['rmse']:.4f}")
    print(f"  R2:   {train_metrics['r2']:.4f}")

    # Evaluate on validation set
    print("\nEvaluating on validation set...")
    val_metrics = evaluate(model, val_loader, device=device)
    print(f"Val Metrics:")
    print(f"  MSE:  {val_metrics['mse']:.4f}")
    print(f"  RMSE: {val_metrics['rmse']:.4f}")
    print(f"  R2:   {val_metrics['r2']:.4f}")

    # Compute Normal Equation baseline for comparison
    print("\nComputing Normal Equation baseline for comparison...")
    normal_eq_predictions = compute_normal_equation_predictions(X_train, y_train, X_val)
    ne_mse = mean_squared_error(y_val, normal_eq_predictions)
    ne_r2 = r2_score(y_val, normal_eq_predictions)
    print(f"Normal Equation Metrics:")
    print(f"  MSE:  {ne_mse:.4f}")
    print(f"  RMSE: {np.sqrt(ne_mse):.4f}")
    print(f"  R2:   {ne_r2:.4f}")

    # Save artifacts
    print("\nSaving artifacts...")
    save_artifacts(model, train_losses, val_losses, train_metrics, val_metrics,
                   normal_eq_predictions)

    # Quality checks
    print("\n" + "=" * 60)
    print("Quality Checks:")
    print("=" * 60)

    # Check 1: Train R2 > 0.6
    train_r2_pass = train_metrics['r2'] > 0.6
    print(f"{'✓' if train_r2_pass else '✗'} Train R2 > 0.6: {train_metrics['r2']:.4f}")

    # Check 2: Val R2 > 0.55
    val_r2_pass = val_metrics['r2'] > 0.55
    print(f"{'✓' if val_r2_pass else '✗'} Val R2 > 0.55: {val_metrics['r2']:.4f}")

    # Check 3: Val RMSE < 1.0
    val_rmse_pass = val_metrics['rmse'] < 1.0
    print(f"{'✓' if val_rmse_pass else '✗'} Val RMSE < 1.0: {val_metrics['rmse']:.4f}")

    # Check 4: PyTorch model within 10% MSE of Normal Equation
    mse_ratio = val_metrics['mse'] / (ne_mse + 1e-8)
    ne_comparison_pass = mse_ratio < 1.1
    print(f"{'✓' if ne_comparison_pass else '✗'} PyTorch MSE within 10% of Normal Equation (ratio < 1.1): {mse_ratio:.4f}")

    # Check 5: Loss decreased during training
    loss_decrease_pass = train_losses[-1] < train_losses[0]
    print(f"{'✓' if loss_decrease_pass else '✗'} Loss decreased: {train_losses[0]:.4f} -> {train_losses[-1]:.4f}")

    # Final summary
    all_pass = (train_r2_pass and val_r2_pass and val_rmse_pass
                and ne_comparison_pass and loss_decrease_pass)

    print("\n" + "=" * 60)
    if all_pass:
        print("PASS: All quality checks passed!")
    else:
        print("FAIL: Some quality checks failed!")
    print("=" * 60)

    return 0 if all_pass else 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
