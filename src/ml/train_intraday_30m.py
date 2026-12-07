
# ============================================================
# INVEST AI - GRU INTRADAY 30-MINUTE TRAINING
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
    "data/processed/intel_intraday_30m_alpaca.npz"
)

MODEL_PATH = Path(
    "models/gru_intel_intraday_30m_2y.pt"
)

RESULTS_PATH = Path(
    "results/experiments/gru_intraday_30m_2y"
)

EPOCHS = 60
BATCH_SIZE = 64
LEARNING_RATE = 0.001
PATIENCE = 8
MIN_DELTA = 1e-6

HIDDEN_SIZE = 32
TARGET_SCALE = 100.0

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_dataset():

    with np.load(DATA_PATH, allow_pickle=False) as data:
        arrays = {
            key: data[key]
            for key in data.files
        }

    X_train = torch.tensor(
        arrays["X_train"], dtype=torch.float32
    )

    X_val = torch.tensor(
        arrays["X_val"], dtype=torch.float32
    )

    y_train = torch.tensor(
        arrays["y_train"], dtype=torch.float32
    ).reshape(-1, 1) * TARGET_SCALE

    y_val = torch.tensor(
        arrays["y_val"], dtype=torch.float32
    ).reshape(-1, 1) * TARGET_SCALE

    return arrays, X_train, y_train, X_val, y_val


# ============================================================
# 4. MAIN TRAINING FUNCTION
# ============================================================

def main():

    arrays, X_train, y_train, X_val, y_val = load_dataset()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Training sequences:", X_train.shape)
    print("Validation sequences:", X_val.shape)
    print("Prediction horizon: 30 minutes")

    # 5. INITIALIZE MODEL

    model = GRUIntraday(
        input_size=X_train.shape[2],
        hidden_size=HIDDEN_SIZE
    ).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    X_val = X_val.to(device)
    y_val = y_val.to(device)

    # 6. EARLY STOPPING VARIABLES

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    history = []

    # ========================================================
    # 7. TRAINING LOOP
    # ========================================================

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running_loss = 0.0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            predictions = model(X_batch)

            loss = criterion(predictions, y_batch)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            running_loss += loss.item() * len(X_batch)

        train_loss = running_loss / len(X_train)

        # ====================================================
        # 8. VALIDATION
        # ====================================================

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
            f"Train MSE x1e4: {train_loss:.5f} | "
            f"Val MSE x1e4: {val_loss:.5f}"
        )

        # ====================================================
        # 9. EARLY STOPPING
        # ====================================================

        if val_loss < best_val_loss - MIN_DELTA:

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

    # ========================================================
    # 10. RESTORE BEST MODEL
    # ========================================================

    model.load_state_dict(best_state)
    model.eval()

    # ========================================================
    # 11. VALIDATION EVALUATION
    # ========================================================

    with torch.no_grad():

        val_predictions = model(X_val)

        gru_mse = criterion(
            val_predictions, y_val
        ).item()

        zero_mse = criterion(
            torch.zeros_like(y_val), y_val
        ).item()

        train_mean = y_train.mean().item()

        mean_mse = criterion(
            torch.full_like(y_val, train_mean),
            y_val
        ).item()

    actual = (
        y_val.cpu().numpy().flatten() / TARGET_SCALE
    )

    predicted = (
        val_predictions.cpu().numpy().flatten()
        / TARGET_SCALE
    )

    direction_accuracy = np.mean(
        (predicted > 0) == (actual > 0)
    )

    # Estimated round-trip trading cost
    fee_bps = 10
    slippage_bps = 5

    round_trip_cost = (
        2 * (fee_bps + slippage_bps) / 10000
    )

    buy_signals = predicted > round_trip_cost

    print("\n========== FINAL VALIDATION RESULTS ==========")

    print("Best epoch:", best_epoch)

    print(f"GRU MSE x1e4: {gru_mse:.5f}")
    print(f"Zero baseline MSE x1e4: {zero_mse:.5f}")
    print(f"Mean baseline MSE x1e4: {mean_mse:.5f}")

    print(
        f"Direction accuracy: "
        f"{direction_accuracy * 100:.2f}%"
    )

    print(
        f"Mean prediction: "
        f"{predicted.mean() * 100:.4f}%"
    )

    print(
        f"Maximum prediction: "
        f"{predicted.max() * 100:.4f}%"
    )

    print(
        f"Minimum prediction: "
        f"{predicted.min() * 100:.4f}%"
    )

    print(
        f"Round-trip cost: "
        f"{round_trip_cost * 100:.2f}%"
    )

    print(
        "BUY signals above costs:",
        int(buy_signals.sum()),
        "/", len(predicted)
    )

    # ========================================================
    # 12. SAVE MODEL AND RESULTS
    # ========================================================

    MODEL_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    RESULTS_PATH.mkdir(
        parents=True, exist_ok=True
    )

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_size": X_train.shape[2],
        "hidden_size": HIDDEN_SIZE,
        "window_size": X_train.shape[1],
        "horizon_bars": 6,
        "bar_minutes": 5,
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
        RESULTS_PATH / "training_history.csv",
        index=False
    )

    pd.DataFrame({
        "actual_return": actual,
        "predicted_return": predicted
    }).to_csv(
        RESULTS_PATH / "validation_predictions.csv",
        index=False
    )

    metrics = {
        "best_epoch": best_epoch,
        "validation_gru_mse_x1e4": gru_mse,
        "validation_zero_mse_x1e4": zero_mse,
        "validation_mean_mse_x1e4": mean_mse,
        "direction_accuracy": float(direction_accuracy),
        "round_trip_cost_pct": round_trip_cost * 100,
        "buy_signals_above_cost": int(buy_signals.sum())
    }

    with open(
        RESULTS_PATH / "validation_metrics.json", "w"
    ) as file:
        json.dump(metrics, file, indent=2)

    print("\nModel saved to:", MODEL_PATH)
    print("Results saved to:", RESULTS_PATH)
    print("Independent test set: NOT evaluated yet")


# ============================================================
# 13. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
