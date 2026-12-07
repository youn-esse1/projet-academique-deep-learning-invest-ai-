
# ============================================================
# INVEST AI - 30-MINUTE INTRADAY DATA PREPARATION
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
    "data/processed/intel_intraday_30m_alpaca.npz"
)

WINDOW_SIZE = 24
HORIZON_BARS = 6  # 6 x 5 minutes = 30 minutes

FEATURES = [
    "return_1",
    "candle_body",
    "range_pct",
    "log_volume",
]


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_data():

    df = pd.read_csv(DATA_PATH)

    df["Datetime"] = pd.to_datetime(
        df["Datetime"], utc=True
    )

    df = df.sort_values("Datetime")

    df = df.drop_duplicates(
        subset="Datetime"
    ).reset_index(drop=True)

    # Identify each New York trading session
    df["session"] = (
        df["Datetime"]
        .dt.tz_convert("America/New_York")
        .dt.strftime("%Y-%m-%d")
    )

    return df


# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================

def create_features(df):

    df = df.copy()

    by_session = df.groupby("session")

    previous_close = by_session["Close"].shift(1)

    # Price change between consecutive 5-minute candles
    df["return_1"] = (
        df["Close"] / previous_close - 1
    )

    # Candle body
    df["candle_body"] = (
        (df["Close"] - df["Open"]) / df["Open"]
    )

    # High-Low amplitude
    df["range_pct"] = (
        (df["High"] - df["Low"]) / df["Open"]
    )

    # Trading volume
    df["log_volume"] = np.log1p(df["Volume"])

    # Target: next candle Open to 6th future candle Close
    next_open = by_session["Open"].shift(-1)

    future_close = by_session["Close"].shift(
        -HORIZON_BARS
    )

    df["target"] = future_close / next_open - 1

    return df


# ============================================================
# 5. CREATE SEQUENCES
# ============================================================

def create_sequences(df):

    X = []
    y = []
    sessions = []

    for session, group in df.groupby(
        "session", sort=True
    ):

        group = group.reset_index(drop=True)

        for i in range(
            WINDOW_SIZE - 1,
            len(group) - HORIZON_BARS
        ):

            window = group.loc[
                i - WINDOW_SIZE + 1:i, FEATURES
            ].to_numpy(dtype=np.float32)

            target = group.loc[i, "target"]

            # Skip invalid values
            if not np.isfinite(window).all():
                continue

            if not np.isfinite(target):
                continue

            # Ensure 5-minute intervals are consecutive
            times = group.loc[
                i - WINDOW_SIZE + 1:
                i + HORIZON_BARS,
                "Datetime"
            ]

            intervals = times.diff().dropna()

            if not intervals.eq(
                pd.Timedelta(minutes=5)
            ).all():
                continue

            X.append(window)
            y.append(float(target))
            sessions.append(session)

    if not X:
        raise ValueError(
            "No valid intraday sequences found"
        )

    return (
        np.stack(X).astype(np.float32),
        np.array(y, dtype=np.float32),
        np.array(sessions)
    )


# ============================================================
# 6. CHRONOLOGICAL SPLIT AND NORMALIZATION
# ============================================================

def split_and_normalize(X, y, sessions):

    days = sorted(np.unique(sessions))

    train_end = int(len(days) * 0.70)
    val_end = int(len(days) * 0.85)

    train_days = days[:train_end]
    val_days = days[train_end:val_end]
    test_days = days[val_end:]

    if not train_days or not val_days or not test_days:
        raise ValueError("Not enough trading sessions")

    train_mask = np.isin(sessions, train_days)
    val_mask = np.isin(sessions, val_days)
    test_mask = np.isin(sessions, test_days)

    X_train = X[train_mask]
    y_train = y[train_mask]

    X_val = X[val_mask]
    y_val = y[val_mask]

    X_test = X[test_mask]
    y_test = y[test_mask]

    if not all(
        len(part) for part in (X_train, X_val, X_test)
    ):
        raise ValueError("One dataset split is empty")

    # Fit normalization ONLY on training data
    mean = X_train.mean(
        axis=(0, 1), keepdims=True
    )

    std = X_train.std(
        axis=(0, 1), keepdims=True
    )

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
        "window_size": np.int32(WINDOW_SIZE),
        "horizon_bars": np.int32(HORIZON_BARS),
        "train_days": np.array(train_days),
        "val_days": np.array(val_days),
        "test_days": np.array(test_days),
    }


# ============================================================
# 7. MAIN FUNCTION
# ============================================================

def main():

    # Load data
    df = load_data()

    print("Original dataset:", df.shape)
    print("Trading sessions:", df["session"].nunique())

    # Feature engineering
    df = create_features(df)

    # Generate sequences
    X, y, sessions = create_sequences(df)

    print("Sequences:", X.shape)
    print("Targets:", y.shape)

    # Split and normalize
    data = split_and_normalize(
        X, y, sessions
    )

    # Save
    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    np.savez_compressed(
        OUTPUT_PATH, **data
    )

    print("\n========== DATASET RESULTS ==========")

    print("TRAIN:", data["X_train"].shape)
    print("VAL:", data["X_val"].shape)
    print("TEST:", data["X_test"].shape)

    print(
        "\nTraining range:",
        data["train_days"][0],
        "to",
        data["train_days"][-1]
    )

    print(
        "Validation range:",
        data["val_days"][0],
        "to",
        data["val_days"][-1]
    )

    print(
        "Test range:",
        data["test_days"][0],
        "to",
        data["test_days"][-1]
    )

    print("\nSaved to:", OUTPUT_PATH)


# ============================================================
# 8. MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
