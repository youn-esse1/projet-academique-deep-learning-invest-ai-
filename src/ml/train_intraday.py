
# ============================================================
# INVEST AI - INTRADAY GRU TRAINING
# ============================================================

# 1. IMPORT LIBRARIES

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from src.ml.gru_intraday import GRUIntraday


# ============================================================
# 2. CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/processed/intel_intraday_5m_alpaca.npz"
)

MODEL_PATH = Path(
    "models/gru_intel_intraday_5m_2y.pt"
)

RESULTS_PATH = Path(
    "results/experiments/gru_intraday_2y"
)

EPOCHS = 60
BATCH_SIZE = 64
LEARNING_RATE = 0.001
PATIENCE = 8
TARGET_SCALE = 100.0


# 3. LOAD DATA

def load_dataset():

    with np.load(DATA_PATH, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}

    X_train = torch.tensor(arrays["X_train"], dtype=torch.float32)
    X_val = torch.tensor(arrays["X_val"], dtype=torch.float32)
    X_test = torch.tensor(arrays["X_test"], dtype=torch.float32)

    y_train = torch.tensor(
        arrays["y_train"], dtype=torch.float32
    ).reshape(-1, 1) * TARGET_SCALE

    y_val = torch.tensor(
        arrays["y_val"], dtype=torch.float32
    ).reshape(-1, 1) * TARGET_SCALE

    y_test = torch.tensor(
        arrays["y_test"], dtype=torch.float32
    ).reshape(-1, 1) * TARGET_SCALE

    return arrays, X_train, y_train, X_val, y_val, X_test, y_test


# 4. TRAINING FUNCTION

def main():

    (
        arrays,
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    ) = load_dataset()

    model = GRUIntraday(
        input_size=X_train.shape[2],
        hidden_size=32
    )

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    history = []

    # 5. TRAINING LOOP

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0.0

        for X_batch, y_batch in loader:

            optimizer.zero_grad()

            predictions = model(X_batch)

            loss = criterion(predictions, y_batch)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(X_batch)

        train_loss = total_loss / len(X_train)

        # 6. VALIDATION

        model.eval()

        with torch.no_grad():

            val_predictions = model(X_val)

            val_loss = criterion(
                val_predictions, y_val
            ).item()

        history.append({
            "epoch": epoch,
            "train_mse_x1e4": train_loss,
            "val_mse_x1e4": val_loss
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train MSE x1e4: {train_loss:.4f} | "
            f"Val MSE x1e4: {val_loss:.4f}"
        )

        # 7. EARLY STOPPING

        if val_loss < best_val_loss - 1e-4:

            best_val_loss = val_loss
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    model.eval()

    # 8. FINAL EVALUATION

    with torch.no_grad():

        val_pred = model(X_val)
        test_pred = model(X_test)

        val_mse = criterion(val_pred, y_val).item()
        test_mse = criterion(test_pred, y_test).item()

        val_zero = criterion(
            torch.zeros_like(y_val), y_val
        ).item()

        test_zero = criterion(
            torch.zeros_like(y_test), y_test
        ).item()

        train_mean = y_train.mean()

        test_mean_baseline = criterion(
            torch.full_like(y_test, train_mean.item()),
            y_test
        ).item()

    print("\n========== FINAL RESULTS ==========")

    print("Best epoch:", best_epoch)
    print(f"Validation GRU MSE x1e4: {val_mse:.4f}")
    print(f"Validation Zero MSE x1e4: {val_zero:.4f}")
    print(f"Test GRU MSE x1e4: {test_mse:.4f}")
    print(f"Test Zero MSE x1e4: {test_zero:.4f}")
    print(f"Test Mean Baseline x1e4: {test_mean_baseline:.4f}")

    # 9. SAVE CHECKPOINT

    MODEL_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    RESULTS_PATH.mkdir(
        parents=True, exist_ok=True
    )

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_size": X_train.shape[2],
        "hidden_size": 32,
        "window_size": X_train.shape[1],
        "target_scale": TARGET_SCALE,
        "feature_names": arrays["features"].tolist(),
        "feature_mean": arrays["mean"].reshape(-1).tolist(),
        "feature_std": arrays["std"].reshape(-1).tolist(),
        "train_end": str(arrays["train_days"][-1]),
        "validation_end": str(arrays["val_days"][-1]),
        "best_epoch": best_epoch,
        "best_val_mse_x1e4": best_val_loss
    }, MODEL_PATH)

    pd.DataFrame(history).to_csv(
        RESULTS_PATH / "intraday_training_history.csv",
        index=False
    )

    pd.DataFrame({
        "actual_return": (
            y_test.numpy().flatten() / TARGET_SCALE
        ),
        "predicted_return": (
            test_pred.numpy().flatten() / TARGET_SCALE
        )
    }).to_csv(
        RESULTS_PATH / "intraday_test_predictions.csv",
        index=False
    )

    metrics = {
        "best_epoch": best_epoch,
        "validation_gru_mse_x1e4": val_mse,
        "validation_zero_mse_x1e4": val_zero,
        "test_gru_mse_x1e4": test_mse,
        "test_zero_mse_x1e4": test_zero,
        "test_mean_baseline_x1e4": test_mean_baseline
    }

    with open(
        RESULTS_PATH / "intraday_model_metrics.json", "w"
    ) as file:
        json.dump(metrics, file, indent=2)

    print("\nModel saved to:", MODEL_PATH)


# 10. ENTRY POINT

if __name__ == "__main__":
    main()
