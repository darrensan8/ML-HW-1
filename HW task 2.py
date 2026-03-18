"""
Logistic Regression (Binary, Raw Tensors) — Manual Sigmoid + Manual Gradients

sigma(z) = 1 / (1 + e^{-z})
Log-loss: L = -(1/N) * sum[ y_i * log(p_i) + (1 - y_i) * log(1 - p_i) ]

No torch.nn, no torch.optim, no autograd.
Two Gaussian clusters, standardized features.
"""

import os
import sys
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score

torch.manual_seed(42)
np.random.seed(42)

N_SAMPLES = 800
N_FEATURES = 4
EPOCHS = 300
LEARNING_RATE = 0.1
BATCH_SIZE = 32


def get_task_metadata():
    return {
        "task_name": "logreg_binary_manual",
        "description": "Binary Logistic Regression — manual sigmoid and gradients, no autograd",
        "n_samples": N_SAMPLES,
        "n_features": N_FEATURES,
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dataloaders(n_samples=N_SAMPLES, batch_size=BATCH_SIZE):
    half = n_samples // 2

    # Class 0: centered at [-1, -1, -1, -1], Class 1: centered at [1, 1, 1, 1]
    X0 = np.random.randn(half, N_FEATURES) + np.array([-1.5] * N_FEATURES)
    X1 = np.random.randn(half, N_FEATURES) + np.array([1.5] * N_FEATURES)
    X = np.vstack([X0, X1])
    y = np.array([0] * half + [1] * half, dtype=np.float32)

    # Shuffle
    idx = np.random.permutation(n_samples)
    X, y = X[idx], y[idx]

    # Standardize
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-8
    X = (X - mean) / std

    split = int(0.8 * n_samples)
    X_train, X_val = torch.FloatTensor(X[:split]), torch.FloatTensor(X[split:])
    y_train, y_val = torch.FloatTensor(y[:split]).unsqueeze(1), torch.FloatTensor(y[split:]).unsqueeze(1)

    train_ds = TensorDataset(X_train, y_train)
    val_ds = TensorDataset(X_val, y_val)
    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True),
            DataLoader(val_ds, batch_size=batch_size, shuffle=False),
            X_train, y_train, X_val, y_val)


def build_model(n_features=N_FEATURES, device=None):
    if device is None:
        device = get_device()
    weights = torch.zeros(n_features, 1, device=device)
    bias = torch.zeros(1, device=device)
    return weights, bias


def _sigmoid(z):
    return 1.0 / (1.0 + torch.exp(-z))


def train(weights, bias, train_loader, val_loader, epochs=EPOCHS, lr=LEARNING_RATE, device=None):
    if device is None:
        device = get_device()

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        t_loss = 0.0
        n_batches = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            n = X_batch.shape[0]

            z = X_batch @ weights + bias
            p = _sigmoid(z)

            # Log-loss
            eps = 1e-8
            loss = -(y_batch * torch.log(p + eps) + (1 - y_batch) * torch.log(1 - p + eps)).mean()
            t_loss += loss.item()

            # Manual gradients
            error = p - y_batch                       # (n, 1)
            grad_w = (X_batch.T @ error) / n          # (features, 1)
            grad_b = error.mean()

            weights -= lr * grad_w
            bias -= lr * grad_b
            n_batches += 1

        train_losses.append(t_loss / n_batches)

        # Val loss
        v_loss = 0.0
        n_val = 0
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            p = _sigmoid(X_batch @ weights + bias)
            loss = -(y_batch * torch.log(p + 1e-8) + (1 - y_batch) * torch.log(1 - p + 1e-8)).mean()
            v_loss += loss.item()
            n_val += 1
        val_losses.append(v_loss / n_val)

        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {train_losses[-1]:.4f} | Val Loss: {val_losses[-1]:.4f}")

    return train_losses, val_losses


def evaluate(weights, bias, data_loader, device=None):
    if device is None:
        device = get_device()

    all_preds, all_labels = [], []
    for X_batch, y_batch in data_loader:
        X_batch = X_batch.to(device)
        p = _sigmoid(X_batch @ weights + bias)
        preds = (p >= 0.5).float().cpu()
        all_preds.append(preds)
        all_labels.append(y_batch)

    preds = torch.cat(all_preds).numpy().flatten()
    labels = torch.cat(all_labels).numpy().flatten()

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)
    return {"accuracy": float(acc), "f1": float(f1)}


def predict(weights, bias, X_data, device=None):
    if device is None:
        device = get_device()
    X_t = torch.FloatTensor(X_data).to(device)
    p = _sigmoid(X_t @ weights + bias)
    return (p >= 0.5).float().cpu().numpy()


def save_artifacts(weights, bias, train_losses, val_losses, train_metrics, val_metrics, output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)
    torch.save({"weights": weights, "bias": bias}, os.path.join(output_dir, "logreg_lvl1_params.pth"))
    with open(os.path.join(output_dir, "training_history.json"), "w") as f:
        json.dump({"train_losses": train_losses, "val_losses": val_losses}, f, indent=2)
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump({"train": train_metrics, "val": val_metrics}, f, indent=2)
    print(f"Artifacts saved to {output_dir}")


def main():
    print("=" * 60)
    print("Task: logreg_binary_manual")
    print("Binary Logistic Regression — Manual Sigmoid + Manual GD")
    print("=" * 60)

    device = get_device()
    print(f"Device: {device}")

    train_loader, val_loader, X_train, y_train, X_val, y_val = make_dataloaders()
    print(f"Train: {len(X_train)} | Val: {len(X_val)}")

    weights, bias = build_model(device=device)
    train_losses, val_losses = train(weights, bias, train_loader, val_loader, device=device)

    train_metrics = evaluate(weights, bias, train_loader, device=device)
    val_metrics = evaluate(weights, bias, val_loader, device=device)

    print(f"\nTrain — Accuracy: {train_metrics['accuracy']:.4f}, F1: {train_metrics['f1']:.4f}")
    print(f"Val   — Accuracy: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1']:.4f}")

    save_artifacts(weights, bias, train_losses, val_losses, train_metrics, val_metrics)

    print("\n" + "=" * 60)
    print("Quality Checks:")

    checks = {
        "Val Accuracy > 0.90": val_metrics["accuracy"] > 0.90,
        "Val F1 > 0.88": val_metrics["f1"] > 0.88,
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
