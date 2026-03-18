"""
Softmax Regression (Multiclass Logistic Regression) — nn.Module + CrossEntropyLoss

Softmax: p_k = exp(z_k) / sum_j(exp(z_j))
Cross-entropy loss: L = -(1/N) * sum_i sum_k [ y_ik * log(p_ik) ]

Uses torch.nn.Module, Adam optimizer, and CrossEntropyLoss.
3-class synthetic blob dataset.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import make_blobs
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

torch.manual_seed(42)
np.random.seed(42)

N_SAMPLES = 900
N_FEATURES = 6
N_CLASSES = 3
EPOCHS = 150
LEARNING_RATE = 0.001
BATCH_SIZE = 32


def get_task_metadata():
    return {
        "task_name": "logreg_softmax_multiclass",
        "description": "Multiclass Softmax Regression using nn.Module + Adam + CrossEntropyLoss",
        "n_classes": N_CLASSES,
        "n_features": N_FEATURES,
        "n_samples": N_SAMPLES,
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dataloaders(n_samples=N_SAMPLES, batch_size=BATCH_SIZE):
    X, y = make_blobs(n_samples=n_samples, n_features=N_FEATURES,
                      centers=N_CLASSES, cluster_std=1.5, random_state=42)

    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)
    y = y.astype(np.int64)

    split = int(0.8 * n_samples)
    X_train, X_val = torch.FloatTensor(X[:split]), torch.FloatTensor(X[split:])
    y_train, y_val = torch.LongTensor(y[:split]), torch.LongTensor(y[split:])

    train_ds = TensorDataset(X_train, y_train)
    val_ds = TensorDataset(X_val, y_val)
    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True),
            DataLoader(val_ds, batch_size=batch_size, shuffle=False),
            X_train, y_train, X_val, y_val)


class SoftmaxRegression(nn.Module):
    """Single linear layer — softmax applied by CrossEntropyLoss internally."""

    def __init__(self, input_dim, n_classes):
        super().__init__()
        self.linear = nn.Linear(input_dim, n_classes)

    def forward(self, x):
        return self.linear(x)  # raw logits; CrossEntropyLoss applies softmax


def build_model(input_dim=N_FEATURES, n_classes=N_CLASSES, device=None):
    if device is None:
        device = get_device()
    model = SoftmaxRegression(input_dim, n_classes)
    return model.to(device)


def train(model, train_loader, val_loader, epochs=EPOCHS, lr=LEARNING_RATE, device=None):
    if device is None:
        device = get_device()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        t_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
        train_losses.append(t_loss / len(train_loader))

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                v_loss += criterion(logits, y_batch).item()
        val_losses.append(v_loss / len(val_loader))

        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {train_losses[-1]:.4f} | Val Loss: {val_losses[-1]:.4f}")

    return train_losses, val_losses


def evaluate(model, data_loader, device=None):
    if device is None:
        device = get_device()

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            logits = model(X_batch)
            preds = torch.argmax(logits, dim=1).cpu()
            all_preds.append(preds)
            all_labels.append(y_batch)

    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    return {"accuracy": float(acc), "macro_f1": float(f1)}


def predict(model, X_data, device=None):
    if device is None:
        device = get_device()
    model.eval()
    with torch.no_grad():
        logits = model(torch.FloatTensor(X_data).to(device))
        return torch.argmax(logits, dim=1).cpu().numpy()


def save_artifacts(model, train_losses, val_losses, train_metrics, val_metrics, output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, "logreg_lvl2_model.pth"))
    with open(os.path.join(output_dir, "training_history.json"), "w") as f:
        json.dump({"train_losses": train_losses, "val_losses": val_losses}, f, indent=2)
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump({"train": train_metrics, "val": val_metrics}, f, indent=2)
    print(f"Artifacts saved to {output_dir}")


def main():
    print("=" * 60)
    print("Task: logreg_softmax_multiclass")
    print("Softmax Regression — nn.Module + Adam + CrossEntropyLoss")
    print("=" * 60)

    device = get_device()
    print(f"Device: {device}")

    train_loader, val_loader, X_train, y_train, X_val, y_val = make_dataloaders()
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Classes: {N_CLASSES}")

    model = build_model(device=device)
    print(f"Model: {model}")

    train_losses, val_losses = train(model, train_loader, val_loader, device=device)

    train_metrics = evaluate(model, train_loader, device=device)
    val_metrics = evaluate(model, val_loader, device=device)

    print(f"\nTrain — Accuracy: {train_metrics['accuracy']:.4f}, Macro-F1: {train_metrics['macro_f1']:.4f}")
    print(f"Val   — Accuracy: {val_metrics['accuracy']:.4f}, Macro-F1: {val_metrics['macro_f1']:.4f}")

    save_artifacts(model, train_losses, val_losses, train_metrics, val_metrics)

    print("\n" + "=" * 60)
    print("Quality Checks:")

    checks = {
        "Val Accuracy > 0.90": val_metrics["accuracy"] > 0.90,
        "Val Macro-F1 > 0.85": val_metrics["macro_f1"] > 0.85,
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
