"""
Polynomial Regression with Ridge Regularization — L2 + SGD

Ridge objective: J(theta) + lambda * sum_j(theta_j^2)
i.e. J(theta) = (1/2N) * ||y - X_poly @ theta||^2 + lambda * ||theta||^2

Uses torch.nn.Linear + torch.optim.SGD with momentum.
Fits nonlinear data: y = x^2 + noise using manual polynomial features.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, r2_score

torch.manual_seed(42)
np.random.seed(42)

N_SAMPLES = 600
POLY_DEGREE = 3
EPOCHS = 200
LEARNING_RATE = 0.01
MOMENTUM = 0.9
LAMBDA = 0.001
BATCH_SIZE = 32


def get_task_metadata():
    return {
        "task_name": "linreg_ridge_poly",
        "description": "Polynomial Regression with Ridge (L2) regularization using SGD + momentum",
        "poly_degree": POLY_DEGREE,
        "lambda": LAMBDA,
        "n_samples": N_SAMPLES,
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def poly_features(X, degree):
    """Expand X into polynomial features [x, x^2, ..., x^degree]."""
    return torch.cat([X ** d for d in range(1, degree + 1)], dim=1)


def make_dataloaders(n_samples=N_SAMPLES, batch_size=BATCH_SIZE):
    X = torch.linspace(-3, 3, n_samples).unsqueeze(1)
    noise = torch.randn(n_samples, 1) * 0.5
    y = X ** 2 + noise

    split = int(0.8 * n_samples)
    X_train_raw, X_val_raw = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    X_train = poly_features(X_train_raw, POLY_DEGREE)
    X_val = poly_features(X_val_raw, POLY_DEGREE)

    # Standardize
    mean = X_train.mean(dim=0)
    std = X_train.std(dim=0) + 1e-8
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    train_ds = TensorDataset(X_train, y_train)
    val_ds = TensorDataset(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, X_train, y_train, X_val, y_val


def build_model(input_dim=POLY_DEGREE, device=None):
    if device is None:
        device = get_device()
    model = nn.Linear(input_dim, 1)
    return model.to(device)


def train(model, train_loader, val_loader, epochs=EPOCHS, lr=LEARNING_RATE, lam=LAMBDA, device=None):
    if device is None:
        device = get_device()

    # SGD with momentum; weight_decay applies L2 regularization (Ridge)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM, weight_decay=lam)
    criterion = nn.MSELoss()

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        t_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
        train_losses.append(t_loss / len(train_loader))

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds = model(X_batch)
                v_loss += criterion(preds, y_batch).item()
        val_losses.append(v_loss / len(val_loader))

        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {train_losses[-1]:.4f} | Val Loss: {val_losses[-1]:.4f}")

    return train_losses, val_losses


def evaluate(model, data_loader, device=None):
    if device is None:
        device = get_device()

    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            preds = model(X_batch).cpu()
            all_preds.append(preds)
            all_targets.append(y_batch)

    preds = torch.cat(all_preds).numpy()
    targets = torch.cat(all_targets).numpy()

    mse = mean_squared_error(targets, preds)
    r2 = r2_score(targets, preds)
    return {"mse": float(mse), "r2": float(r2)}


def predict(model, X_data, device=None):
    if device is None:
        device = get_device()
    model.eval()
    with torch.no_grad():
        return model(torch.FloatTensor(X_data).to(device)).cpu().numpy()


def save_artifacts(model, train_losses, val_losses, train_metrics, val_metrics, output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, "linreg_lvl3_model.pth"))
    with open(os.path.join(output_dir, "training_history.json"), "w") as f:
        json.dump({"train_losses": train_losses, "val_losses": val_losses}, f, indent=2)
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump({"train": train_metrics, "val": val_metrics}, f, indent=2)
    print(f"Artifacts saved to {output_dir}")


def main():
    print("=" * 60)
    print("Task: linreg_ridge_poly")
    print("Polynomial Regression — Ridge L2 + SGD Momentum")
    print("=" * 60)

    device = get_device()
    print(f"Device: {device}")

    train_loader, val_loader, X_train, y_train, X_val, y_val = make_dataloaders()
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Features: {X_train.shape[1]}")

    model = build_model(device=device)
    print(f"Model: {model}")

    train_losses, val_losses = train(model, train_loader, val_loader, device=device)

    train_metrics = evaluate(model, train_loader, device=device)
    val_metrics = evaluate(model, val_loader, device=device)

    print(f"\nTrain — MSE: {train_metrics['mse']:.4f}, R2: {train_metrics['r2']:.4f}")
    print(f"Val   — MSE: {val_metrics['mse']:.4f}, R2: {val_metrics['r2']:.4f}")

    overfit_ratio = val_metrics["mse"] / (train_metrics["mse"] + 1e-8)
    print(f"Overfit ratio (val_mse / train_mse): {overfit_ratio:.4f}")

    save_artifacts(model, train_losses, val_losses, train_metrics, val_metrics)

    print("\n" + "=" * 60)
    print("Quality Checks:")

    checks = {
        "Val R2 > 0.8": val_metrics["r2"] > 0.8,
        "Val MSE < 1.0": val_metrics["mse"] < 1.0,
        "No severe overfit (ratio < 3.0)": overfit_ratio < 3.0,
        "Loss decreased": val_losses[-1] < val_losses[0],
    }

    all_pass = True
    for name, result in checks.items():
        print(f"{'✓' if result else '✗'} {name}")
        if not result:
            all_pass = False

    print("=" * 60)
    print("PASS" if all_pass else "FAIL")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
