
# ============================================================
# INVEST AI - TCN INTRADAY CLASSIFIER
# ============================================================

# 1. IMPORT LIBRARIES

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/processed/intel_intraday_30m_alpaca.npz"
)

MODEL_PATH = Path(
    "models/tcn_intraday_classifier_30m_2y.pt"
)

RESULTS_DIR = Path(
    "results/experiments/tcn_intraday_30m"
)

THRESHOLD = 0.003

EPOCHS = 40
BATCH_SIZE = 128
LEARNING_RATE = 0.001
PATIENCE = 7

HIDDEN_SIZE = 32
DROPOUT = 0.1

CLASS_NAMES = ["SELL", "HOLD", "BUY"]

torch.manual_seed(42)
np.random.seed(42)


# ============================================================
# 3. CREATE LABELS
# ============================================================

def create_labels(returns):

    return np.where(
        returns > THRESHOLD,
        2,
        np.where(
            returns < -THRESHOLD,
            0,
            1
        )
    ).astype(np.int64)


# ============================================================
# 4. CAUSAL RESIDUAL BLOCK
# ============================================================

class ResidualBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        dilation,
        kernel_size=3,
        dropout=0.1
    ):
        super().__init__()

        padding = (kernel_size - 1) * dilation

        self.network = nn.Sequential(
            nn.ConstantPad1d((padding, 0), value=0.0),

            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                dilation=dilation
            ),

            nn.ReLU(),
            nn.Dropout(dropout),

            nn.ConstantPad1d((padding, 0), value=0.0),

            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size=kernel_size,
                dilation=dilation
            ),

            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.shortcut = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):
        result = self.network(x)
        residual = self.shortcut(x)

        return F.relu(result + residual)


# ============================================================
# 5. TCN ARCHITECTURE
# ============================================================

class TCNClassifier(nn.Module):

    def __init__(self, input_size=4, hidden_size=32):

        super().__init__()

        self.tcn = nn.Sequential(

            ResidualBlock(
                input_size, hidden_size,
                dilation=1, dropout=DROPOUT
            ),

            ResidualBlock(
                hidden_size, hidden_size,
                dilation=2, dropout=DROPOUT
            ),

            ResidualBlock(
                hidden_size, hidden_size,
                dilation=4, dropout=DROPOUT
            ),
        )

        self.fc = nn.Linear(hidden_size, 3)

    def forward(self, x):

        # (batch, time, features)
        # -> (batch, features, time)

        x = x.transpose(1, 2)

        features = self.tcn(x)

        # Last temporal position
        last_features = features[:, :, -1]

        return self.fc(last_features)


# ============================================================
# 6. LOAD DATA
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

    y_train = create_labels(arrays["y_train"])
    y_val = create_labels(arrays["y_val"])

    return arrays, X_train, y_train, X_val, y_val


# ============================================================
# 7. MAIN TRAINING
# ============================================================

def main():

    arrays, X_train, y_train, X_val, y_val = (
        load_dataset()
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)

    model = TCNClassifier(
        input_size=X_train.shape[2],
        hidden_size=HIDDEN_SIZE
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    loader = DataLoader(
        TensorDataset(
            X_train,
            torch.tensor(y_train, dtype=torch.long)
        ),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    X_val = X_val.to(device)

    y_val_tensor = torch.tensor(
        y_val, dtype=torch.long, device=device
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    history = []

    # ========================================================
    # 8. TRAINING LOOP
    # ========================================================

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running_loss = 0.0

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            logits = model(X_batch)

            loss = criterion(logits, y_batch)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            running_loss += loss.item() * len(X_batch)

        train_loss = running_loss / len(X_train)

        # ====================================================
        # 9. VALIDATION
        # ====================================================

        model.eval()

        with torch.no_grad():

            val_logits = model(X_val)

            val_loss = criterion(
                val_logits, y_val_tensor
            ).item()

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train CE: {train_loss:.5f} | "
            f"Val CE: {val_loss:.5f}"
        )

        # ====================================================
        # 10. EARLY STOPPING
        # ====================================================

        if val_loss < best_loss - 1e-5:

            best_loss = val_loss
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

    # ========================================================
    # 12. FINAL VALIDATION
    # ========================================================

    with torch.no_grad():

        probabilities = torch.softmax(
            model(X_val), dim=1
        ).cpu().numpy()

    predictions = probabilities.argmax(axis=1)

    accuracy = accuracy_score(
        y_val, predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_val, predictions
    )

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    majority_class = np.bincount(
        y_train, minlength=3
    ).argmax()

    baseline_accuracy = accuracy_score(
        y_val,
        np.full_like(y_val, majority_class)
    )

    print("\n========== TCN RESULTS ==========")

    print("Best epoch:", best_epoch)

    print(
        f"Validation accuracy: "
        f"{accuracy * 100:.2f}%"
    )

    print(
        f"Majority baseline: "
        f"{baseline_accuracy * 100:.2f}%"
    )

    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy * 100:.2f}%"
    )

    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification report:")

    print(
        classification_report(
            y_val,
            predictions,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    for i, name in enumerate(CLASS_NAMES):

        print(
            f"{name} signals:",
            int((predictions == i).sum())
        )

    # ========================================================
    # 13. SAVE RESULTS
    # ========================================================

    MODEL_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_size": X_train.shape[2],
        "hidden_size": HIDDEN_SIZE,
        "window_size": X_train.shape[1],
        "horizon_bars": 6,
        "threshold": THRESHOLD,
        "feature_names": arrays["features"].tolist(),
        "feature_mean": arrays["mean"].reshape(-1).tolist(),
        "feature_std": arrays["std"].reshape(-1).tolist(),
        "train_end": str(arrays["train_days"][-1]),
        "validation_end": str(arrays["val_days"][-1]),
        "best_epoch": best_epoch,
    }, MODEL_PATH)

    pd.DataFrame(history).to_csv(
        RESULTS_DIR / "training_history.csv",
        index=False
    )

    pd.DataFrame({
        "actual_class": y_val,
        "predicted_class": predictions,
        "prob_sell": probabilities[:, 0],
        "prob_hold": probabilities[:, 1],
        "prob_buy": probabilities[:, 2],
    }).to_csv(
        RESULTS_DIR / "validation_predictions.csv",
        index=False
    )

    print("\nModel saved:", MODEL_PATH)
    print("Independent TEST not evaluated")


# ============================================================
# 14. MAIN
# ============================================================

if __name__ == "__main__":
    main()
