
# ============================================================
# INVEST AI - LIGHTGBM INTRADAY CLASSIFIER
# ============================================================

# 1. IMPORT LIBRARIES

import json
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)

# ============================================================
# 2. CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/processed/intel_intraday_30m_alpaca.npz"
)

MODEL_PATH = Path(
    "models/lightgbm_intraday_30m_2y.txt"
)

RESULTS_DIR = Path(
    "results/experiments/lightgbm_intraday_30m"
)

THRESHOLD = 0.003

CLASS_NAMES = ["SELL", "HOLD", "BUY"]

# ============================================================
# 3. CREATE CLASSIFICATION LABELS
# ============================================================

def create_labels(returns):

    # 0 = SELL
    # 1 = HOLD
    # 2 = BUY

    return np.where(
        returns > THRESHOLD,
        2,
        np.where(returns < -THRESHOLD, 0, 1)
    ).astype(np.int64)


# ============================================================
# 4. EXTRACT FEATURES
# ============================================================

def extract_features(X):

    # X shape: (samples, 24, 4)

    n_samples, window, n_features = X.shape

    # Flatten the historical sequence
    flat = X.reshape(n_samples, -1)

    extra = []

    # Statistics over recent candles
    for period in (6, 12, 24):

        recent = X[:, -period:, :]

        extra.append(recent.mean(axis=1))
        extra.append(recent.std(axis=1))

    # Difference between latest and previous candle
    momentum = X[:, -1, :] - X[:, -2, :]

    extra.append(momentum)

    return np.concatenate(
        [flat, *extra],
        axis=1
    ).astype(np.float32)


# ============================================================
# 5. LOAD DATA
# ============================================================

def load_dataset():

    with np.load(DATA_PATH, allow_pickle=False) as data:

        X_train = data["X_train"]
        X_val = data["X_val"]

        y_train = create_labels(data["y_train"])
        y_val = create_labels(data["y_val"])

        train_end = str(data["train_days"][-1])
        val_end = str(data["val_days"][-1])

    return (
        X_train, y_train,
        X_val, y_val,
        train_end, val_end
    )


# ============================================================
# 6. MAIN TRAINING
# ============================================================

def main():

    (
        X_train, y_train,
        X_val, y_val,
        train_end, val_end
    ) = load_dataset()

    X_train = extract_features(X_train)
    X_val = extract_features(X_val)

    print("\n========== DATASET ==========")

    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Features:", X_train.shape[1])

    # LightGBM datasets
    train_data = lgb.Dataset(
        X_train,
        label=y_train
    )

    val_data = lgb.Dataset(
        X_val,
        label=y_val,
        reference=train_data
    )

    # ========================================================
    # 7. MODEL PARAMETERS
    # ========================================================

    params = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "verbosity": -1,
        "seed": 42,
        "num_threads": 4,
    }

    # ========================================================
    # 8. TRAIN
    # ========================================================

    print("\nTraining LightGBM...")

    model = lgb.train(
        params,
        train_data,
        num_boost_round=400,
        valid_sets=[val_data],
        valid_names=["validation"],
        callbacks=[
            lgb.early_stopping(40),
            lgb.log_evaluation(50),
        ]
    )

    # ========================================================
    # 9. VALIDATION PREDICTIONS
    # ========================================================

    probabilities = model.predict(
        X_val,
        num_iteration=model.best_iteration
    )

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

    # Majority baseline based on training data
    majority_class = np.bincount(
        y_train, minlength=3
    ).argmax()

    baseline_accuracy = accuracy_score(
        y_val,
        np.full_like(y_val, majority_class)
    )

    # ========================================================
    # 10. DISPLAY RESULTS
    # ========================================================

    print("\n========== LIGHTGBM RESULTS ==========")

    print("Best iteration:", model.best_iteration)

    print(f"Validation accuracy: {accuracy * 100:.2f}%")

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
    # 11. SAVE MODEL AND RESULTS
    # ========================================================

    MODEL_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    model.save_model(
        str(MODEL_PATH),
        num_iteration=model.best_iteration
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

    metrics = {
        "best_iteration": model.best_iteration,
        "accuracy": accuracy,
        "baseline_accuracy": baseline_accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "threshold": THRESHOLD,
        "train_end": train_end,
        "validation_end": val_end,
    }

    with open(
        RESULTS_DIR / "validation_metrics.json",
        "w"
    ) as file:

        json.dump(metrics, file, indent=2)

    print("\nModel saved:", MODEL_PATH)
    print("Results saved:", RESULTS_DIR)
    print("Independent test: NOT evaluated")


# ============================================================
# 12. MAIN
# ============================================================

if __name__ == "__main__":
    main()
