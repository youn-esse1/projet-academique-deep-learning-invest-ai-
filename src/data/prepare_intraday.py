
# ============================================================
# INVEST AI - INTRADAY DATA PREPARATION
# ============================================================

# 1. IMPORT LIBRARIES

from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# 2. CONFIGURATION
# ============================================================

DATA_PATH = Path("data/raw/intel_5m_alpaca_sip.csv")

OUTPUT_PATH = Path(
    "data/processed/intel_intraday_5m_alpaca.npz"
)

WINDOW_SIZE = 24

FEATURES = [
    "return_1",
    "candle_body",
    "range_pct",
    "log_volume",
]


# 3. LOAD DATA

def load_data():

    df = pd.read_csv(DATA_PATH)

    # Convert timestamps to a common timezone
    df["Datetime"] = pd.to_datetime(
        df["Datetime"], utc=True
    )

    df = df.sort_values("Datetime")
    df = df.drop_duplicates("Datetime")

    # Identify each New York trading session
    df["session"] = (
        df["Datetime"]
        .dt.tz_convert("America/New_York")
        .dt.strftime("%Y-%m-%d")
    )

    return df.reset_index(drop=True)


# 4. FEATURE ENGINEERING

def create_features(df):

    df = df.copy()

    previous_close = (
        df.groupby("session")["Close"].shift(1)
    )

    df["return_1"] = (
        df["Close"] / previous_close - 1
    )

    df["candle_body"] = (
        (df["Close"] - df["Open"]) / df["Open"]
    )

    df["range_pct"] = (
        (df["High"] - df["Low"]) / df["Open"]
    )

    df["log_volume"] = np.log1p(df["Volume"])

    # Target: next candle Open-to-Close return
    next_open = df.groupby("session")["Open"].shift(-1)
    next_close = df.groupby("session")["Close"].shift(-1)

    df["target"] = next_close / next_open - 1

    return df


# 5. CREATE SEQUENCES

def create_sequences(df):

    X, y, sessions = [], [], []

    for session, group in df.groupby("session", sort=True):

        group = group.reset_index(drop=True)

        for i in range(WINDOW_SIZE - 1, len(group) - 1):

            window = group.loc[
                i - WINDOW_SIZE + 1:i, FEATURES
            ].to_numpy(dtype=np.float32)

            target = group.loc[i, "target"]

            if not np.isfinite(window).all():
                continue

            if not np.isfinite(target):
                continue

            X.append(window)
            y.append(target)
            sessions.append(session)

    if not X:
        raise ValueError("No valid intraday sequences found")

    return (
        np.stack(X).astype(np.float32),
        np.array(y, dtype=np.float32),
        np.array(sessions),
    )


# 6. CHRONOLOGICAL SPLIT AND NORMALIZATION

def split_and_normalize(X, y, sessions):

    days = sorted(np.unique(sessions))

    train_end = int(len(days) * 0.70)
    val_end = int(len(days) * 0.85)

    train_days = days[:train_end]
    val_days = days[train_end:val_end]
    test_days = days[val_end:]

    train_mask = np.isin(sessions, train_days)
    val_mask = np.isin(sessions, val_days)
    test_mask = np.isin(sessions, test_days)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    # Fit the scaler ONLY on training data
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)

    std = np.where(std < 1e-8, 1.0, std)

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "mean": mean,
        "std": std,
        "features": np.array(FEATURES),
        "train_days": np.array(train_days),
        "val_days": np.array(val_days),
        "test_days": np.array(test_days),
    }


# 7. MAIN FUNCTION

def main():

    df = load_data()

    print("Original dataset:", df.shape)
    print("Trading sessions:", df["session"].nunique())

    df = create_features(df)

    X, y, sessions = create_sequences(df)

    print("Sequences:", X.shape)
    print("Targets:", y.shape)

    data = split_and_normalize(X, y, sessions)

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    np.savez_compressed(OUTPUT_PATH, **data)

    print("\nTRAIN:", data["X_train"].shape)
    print("VAL:", data["X_val"].shape)
    print("TEST:", data["X_test"].shape)

    print("\nTraining range:",
          data["train_days"][0],
          "to", data["train_days"][-1])

    print("Validation range:",
          data["val_days"][0],
          "to", data["val_days"][-1])

    print("Test range:",
          data["test_days"][0],
          "to", data["test_days"][-1])

    print("\nSaved to:", OUTPUT_PATH)


# 8. ENTRY POINT

if __name__ == "__main__":
    main()
