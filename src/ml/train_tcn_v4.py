
# ============================================================
# INVEST AI V4 - MULTI-HORIZON TCN CLASSIFIER
# ============================================================

# 1. IMPORTS

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 2. CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/processed/intel_intraday_v4.npz"
)

MODEL_PATH = Path(
    "models/tcn_intraday_v4.pt"
)

RESULTS_DIR = Path(
    "results/experiments/tcn_intraday_v4"
)

HORIZONS = (3, 6, 12)  # 15, 30, 60 minutes

THRESHOLD = 0.003  # +/- 0.30%

CLASS_NAMES = ("SELL", "HOLD", "BUY")

EPOCHS = 40
BATCH_SIZE = 128
PATIENCE = 7
LEARNING_RATE = 0.001

HIDDEN_SIZE = 32
DROPOUT = 0.15
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)


# ============================================================
# 3. CREATE CLASSIFICATION LABELS
# ============================================================

def make_labels(returns):

    # 0 = Downward movement (SELL)
    # 1 = Small movement (HOLD)
    # 2 = Upward movement (BUY)

    return np.where(
        returns > THRESHOLD,
        2,
        np.where(returns < -THRESHOLD, 0, 1)
    ).astype(np.int64)


# ============================================================
# 4. CAUSAL CONVOLUTION BLOCK
# ============================================================

class CausalBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        dilation
    ):

        super().__init__()

        padding = 2 * dilation

        self.layers = nn.Sequential(

            nn.ConstantPad1d(
                (padding, 0), value=0.0
            ),

            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=3,
                dilation=dilation
            ),

            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.ConstantPad1d(
                (padding, 0), value=0.0
            ),

            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size=3,
                dilation=dilation
            ),

            nn.ReLU(),
            nn.Dropout(DROPOUT),
        )

        self.skip = (
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=1
            )
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):

        result = self.layers(x)
        residual = self.skip(x)

        return F.relu(result + residual)


# ============================================================
# 5. MULTI-HORIZON TCN ARCHITECTURE
# ============================================================

class TCNMultiHorizon(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=32,
        n_horizons=3
    ):

        super().__init__()

        self.encoder = nn.Sequential(

            CausalBlock(
                input_size,
                hidden_size,
                dilation=1
            ),

            CausalBlock(
                hidden_size,
                hidden_size,
                dilation=2
            ),

            CausalBlock(
                hidden_size,
                hidden_size,
                dilation=4
            ),
        )

        # One classification head per horizon
        self.heads = nn.ModuleList([
            nn.Linear(hidden_size, 3)
            for _ in range(n_horizons)
        ])

    def forward(self, x):

        # Input: (batch, 24, 12)

        x = x.transpose(1, 2)

        features = self.encoder(x)

        last_features = features[:, :, -1]

        outputs = [
            head(last_features)
            for head in self.heads
        ]

        # Output: (batch, 3 horizons, 3 classes)
        return torch.stack(outputs, dim=1)


# ============================================================
# 6. LOAD TRAIN AND VALIDATION
# ============================================================

def load_data():

    with np.load(
        DATA_PATH,
        allow_pickle=False
    ) as data:

        arrays = {
            key: data[key]
            for key in data.files
        }

    dataset_horizons = tuple(
        int(h)
        for h in arrays["horizons_bars"]
    )

    if dataset_horizons != HORIZONS:
        raise ValueError(
            f"Unexpected horizons: {dataset_horizons}"
        )

    X_train = torch.tensor(
        arrays["X_train"],
        dtype=torch.float32
    )

    X_val = torch.tensor(
        arrays["X_val"],
        dtype=torch.float32
    )

    y_train = torch.tensor(
        make_labels(arrays["y_train"]),
        dtype=torch.long
    )

    y_val = torch.tensor(
        make_labels(arrays["y_val"]),
        dtype=torch.long
    )

    if X_train.shape[2] != len(arrays["features"]):
        raise ValueError("Feature count mismatch")

    return arrays, X_train, y_train, X_val, y_val


# ============================================================
# 7. MAIN TRAINING FUNCTION
# ============================================================

def main():

    arrays, X_train, y_train, X_val, y_val = (
        load_data()
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("TRAIN:", X_train.shape, y_train.shape)
    print("VAL:", X_val.shape, y_val.shape)
    print("TEST: reserved, not evaluated")

    # Initialize model
    model = TCNMultiHorizon(
        input_size=X_train.shape[2],
        hidden_size=HIDDEN_SIZE,
        n_horizons=len(HORIZONS)
    ).to(device)

    # Optimizer and loss
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    criterion = nn.CrossEntropyLoss()

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    X_val = X_val.to(device)
    y_val = y_val.to(device)

    best_val = float("inf")
    best_state = None
    best_epoch = 0

    patience_counter = 0
    history = []

    # ========================================================
    # 8. TRAINING LOOP
    # ========================================================

    for epoch in range(1, EPOCHS + 1):

        model.train()
        total_loss = 0.0

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            logits = model(X_batch)

            # Flatten horizon/class dimensions
            loss = criterion(
                logits.reshape(-1, 3),
                y_batch.reshape(-1)
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += (
                loss.item() * len(X_batch)
            )

        train_loss = total_loss / len(X_train)

        # ====================================================
        # 9. VALIDATION
        # ====================================================

        model.eval()

        with torch.no_grad():

            val_logits = model(X_val)

            val_loss = criterion(
                val_logits.reshape(-1, 3),
                y_val.reshape(-1)
            ).item()

        history.append({
            "epoch": epoch,
            "train_ce": train_loss,
            "val_ce": val_loss
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train CE: {train_loss:.5f} | "
            f"Val CE: {val_loss:.5f}"
        )

        # ====================================================
        # 10. EARLY STOPPING
        # ====================================================

        if val_loss < best_val - 1e-5:

            best_val = val_loss
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print(
                f"\nEarly stopping at epoch {epoch}"
            )
            break

    # ========================================================
    # 11. RESTORE BEST MODEL
    # ========================================================

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():

        probabilities = torch.softmax(
            model(X_val),
            dim=-1
        ).cpu().numpy()

    predictions = probabilities.argmax(axis=-1)

    actual = y_val.cpu().numpy()
    train_labels = y_train.cpu().numpy()

    # ========================================================
    # 12. VALIDATION METRICS
    # ========================================================

    print("\n========== V4 VALIDATION RESULTS ==========")

    print("Best epoch:", best_epoch)
    print(f"Best validation CE: {best_val:.5f}")

    metrics = {
        "best_epoch": best_epoch,
        "best_val_ce": best_val,
        "threshold": THRESHOLD,
        "horizons_minutes": [15, 30, 60]
    }

    predictions_df = pd.DataFrame({
        "session": arrays["sessions_val"],
        "decision_time": arrays["decision_time_val"],
        "entry_time": arrays["entry_time_val"],
        "entry_open": arrays["entry_open_val"],
    })

    for j, h in enumerate(HORIZONS):

        minutes = h * 5

        majority_class = int(
            np.bincount(
                train_labels[:, j],
                minlength=3
            ).argmax()
        )

        baseline = np.full_like(
            actual[:, j],
            majority_class
        )

        accuracy = accuracy_score(
            actual[:, j],
            predictions[:, j]
        )

        balanced_acc = balanced_accuracy_score(
            actual[:, j],
            predictions[:, j]
        )

        macro_f1 = f1_score(
            actual[:, j],
            predictions[:, j],
            average="macro",
            zero_division=0
        )

        baseline_acc = accuracy_score(
            actual[:, j],
            baseline
        )

        n_buy = int(
            (predictions[:, j] == 2).sum()
        )

        print(f"\n--- HORIZON {minutes} MIN ---")

        print(
            f"Accuracy: {accuracy * 100:.2f}%"
        )

        print(
            f"Majority baseline: "
            f"{baseline_acc * 100:.2f}%"
        )

        print(
            f"Balanced accuracy: "
            f"{balanced_acc * 100:.2f}%"
        )

        print(f"Macro F1: {macro_f1:.4f}")

        print("BUY signals:", n_buy)

        metrics[f"{minutes}m"] = {
            "accuracy": accuracy,
            "majority_baseline_accuracy": baseline_acc,
            "balanced_accuracy": balanced_acc,
            "macro_f1": macro_f1,
            "buy_signals": n_buy,
        }

        # Store predictions for backtesting
        predictions_df[
            f"actual_return_{minutes}m"
        ] = arrays["y_val"][:, j]

        predictions_df[
            f"actual_class_{minutes}m"
        ] = actual[:, j]

        predictions_df[
            f"predicted_class_{minutes}m"
        ] = predictions[:, j]

        for class_index, name in enumerate(CLASS_NAMES):

            predictions_df[
                f"prob_{name.lower()}_{minutes}m"
            ] = probabilities[:, j, class_index]

        predictions_df[
            f"exit_time_{minutes}m"
        ] = arrays[f"exit_time_{h}_val"]

        predictions_df[
            f"exit_close_{minutes}m"
        ] = arrays[f"exit_close_{h}_val"]

    # ========================================================
    # 13. SAVE MODEL
    # ========================================================

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_size": int(X_train.shape[2]),
        "hidden_size": HIDDEN_SIZE,
        "window_size": int(X_train.shape[1]),
        "horizons_bars": list(HORIZONS),
        "threshold": THRESHOLD,
        "class_names": list(CLASS_NAMES),
        "feature_names": arrays["features"].tolist(),
        "feature_mean": arrays["mean"].reshape(-1).tolist(),
        "feature_std": arrays["std"].reshape(-1).tolist(),
        "train_end": str(arrays["train_days"][-1]),
        "validation_end": str(arrays["val_days"][-1]),
        "best_epoch": best_epoch,
    }, MODEL_PATH)

    # ========================================================
    # 14. SAVE TRAINING RESULTS
    # ========================================================

    pd.DataFrame(history).to_csv(
        RESULTS_DIR / "training_history.csv",
        index=False
    )

    predictions_df.to_csv(
        RESULTS_DIR / "validation_predictions.csv",
        index=False
    )

    with open(
        RESULTS_DIR / "validation_metrics.json",
        "w"
    ) as file:

        json.dump(metrics, file, indent=2)

    print("\nModel saved:", MODEL_PATH)
    print("Results saved:", RESULTS_DIR)
    print("Independent TEST: not evaluated")
    print("Official investment: not affected")


# ============================================================
# 15. MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
