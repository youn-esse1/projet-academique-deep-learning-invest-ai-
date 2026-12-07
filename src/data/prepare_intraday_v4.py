
# ============================================================
# INVEST AI V4 - MULTI-HORIZON INTRADAY DATA PREPARATION
# ============================================================

# 1. IMPORT LIBRARIES

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 2. CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/raw/intel_5m_alpaca_sip.csv"
)

OUTPUT_PATH = Path(
    "data/processed/intel_intraday_v4.npz"
)

WINDOW_SIZE = 24

# 5-minute bars: 3=15min, 6=30min, 12=60min
HORIZONS = (3, 6, 12)

BAR_MINUTES = 5

FEATURES = [
    "return_1",
    "candle_body",
    "range_pct",
    "close_location",
    "log_volume",
    "relative_volume_12",
    "momentum_6",
    "volatility_12",
    "rsi_14",
    "atr_14_pct",
    "ema_gap_12",
    "session_progress",
]


# ============================================================
# 3. LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    df = pd.read_csv(DATA_PATH)

    required = [
        "Datetime", "Open", "High",
        "Low", "Close", "Volume"
    ]

    missing = sorted(
        set(required) - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df["Datetime"] = pd.to_datetime(
        df["Datetime"], utc=True
    )

    df = (
        df[required]
        .sort_values("Datetime")
        .drop_duplicates("Datetime")
        .reset_index(drop=True)
    )

    prices = df[
        ["Open", "High", "Low", "Close"]
    ]

    numeric_data = df[
        ["Open", "High", "Low", "Close", "Volume"]
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(numeric_data).all():
        raise ValueError(
            "Market data contains NaN or infinity"
        )

    if (
        (prices <= 0).any().any()
        or (df["Volume"] < 0).any()
    ):
        raise ValueError(
            "Invalid market prices or volume"
        )

    ny_time = df["Datetime"].dt.tz_convert(
        "America/New_York"
    )

    df["session"] = ny_time.dt.strftime(
        "%Y-%m-%d"
    )

    # Trading-session progress, between 0 and 1
    df["session_progress"] = (
        (
            ny_time.dt.hour * 60
            + ny_time.dt.minute
            - 570
        ) / 390.0
    ).astype("float32")

    return df


# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================

def create_features(df):

    df = df.copy()

    group = df.groupby(
        "session", sort=False
    )

    previous_close = group["Close"].shift(1)

    # FEATURE 1: 5-minute return
    df["return_1"] = (
        df["Close"] / previous_close - 1
    )

    # FEATURE 2: candle body
    df["candle_body"] = (
        df["Close"] / df["Open"] - 1
    )

    # FEATURE 3: candle range
    df["range_pct"] = (
        (df["High"] - df["Low"]) / df["Open"]
    )

    # FEATURE 4: position of close inside candle
    candle_range = df["High"] - df["Low"]

    df["close_location"] = np.where(
        candle_range > 0,
        (
            (df["Close"] - df["Low"])
            / candle_range.replace(0, np.nan)
        ),
        0.5
    )

    # FEATURE 5: log volume
    df["log_volume"] = np.log1p(
        df["Volume"]
    )

    # FEATURE 6: volume relative to previous bars
    volume_average = group["Volume"].transform(
        lambda s: s.rolling(
            12, min_periods=12
        ).mean()
    )

    df["relative_volume_12"] = (
        df["Volume"]
        / volume_average.replace(0, np.nan)
    )

    # FEATURE 7: momentum over 6 candles
    df["momentum_6"] = (
        df["Close"] / group["Close"].shift(6) - 1
    )

    # FEATURE 8: recent volatility
    df["volatility_12"] = (
        df.groupby("session")["return_1"]
        .transform(
            lambda s: s.rolling(
                12, min_periods=12
            ).std(ddof=0)
        )
    )

    # FEATURE 9: RSI (14 periods)
    delta = df["Close"] - previous_close

    gains = delta.clip(lower=0)
    losses = (-delta).clip(lower=0)

    avg_gain = gains.groupby(
        df["session"]
    ).transform(
        lambda s: s.rolling(
            14, min_periods=14
        ).mean()
    )

    avg_loss = losses.groupby(
        df["session"]
    ).transform(
        lambda s: s.rolling(
            14, min_periods=14
        ).mean()
    )

    total_change = avg_gain + avg_loss

    df["rsi_14"] = (
        avg_gain
        / total_change.replace(0, np.nan)
    ).fillna(0.5)

    df.loc[
        total_change.isna(), "rsi_14"
    ] = np.nan

    # FEATURE 10: ATR (14 periods)
    true_range = pd.concat(
        [
            candle_range,
            (df["High"] - previous_close).abs(),
            (df["Low"] - previous_close).abs(),
        ],
        axis=1
    ).max(axis=1)

    df["true_range"] = true_range

    df["atr_14_pct"] = (
        df.groupby("session")["true_range"]
        .transform(
            lambda s: s.rolling(
                14, min_periods=14
            ).mean()
        )
        / df["Close"]
    )

    # FEATURE 11: distance from EMA (12 periods)
    ema12 = group["Close"].transform(
        lambda s: s.ewm(
            span=12,
            adjust=False
        ).mean()
    )

    df["ema_gap_12"] = (
        df["Close"] / ema12 - 1
    )

    # FEATURE 12: session_progress
    # Already calculated during load_data()

    return df


# ============================================================
# 5. CREATE MULTI-HORIZON SEQUENCES
# ============================================================

def create_sequences(df):

    X = []
    y = []
    sessions = []

    decision_times = []
    entry_times = []
    entry_opens = []

    exit_times = {
        h: [] for h in HORIZONS
    }

    exit_closes = {
        h: [] for h in HORIZONS
    }

    max_horizon = max(HORIZONS)


    for session, group in df.groupby(
        "session", sort=True
    ):

        group = group.reset_index(drop=True)

        if len(group) < WINDOW_SIZE + max_horizon:
            continue

        features = group[FEATURES].to_numpy(
            dtype=np.float32
        )

        opens = group["Open"].to_numpy(
            dtype=np.float64
        )

        closes = group["Close"].to_numpy(
            dtype=np.float64
        )

        times = group["Datetime"]

        # ============================================================
        # CHECK CONSECUTIVE 5-MINUTE CANDLES
        # ============================================================

        expected_interval = pd.Timedelta(
            minutes=BAR_MINUTES
        )

        # Calculate actual time differences
        intervals = times.diff()

        # Identify missing or irregular candles
        gaps = intervals.ne(
            expected_interval
        ).to_numpy(copy=True)

        # First candle has no previous candle
        gaps[0] = False

        # Count gaps cumulatively
        gap_prefix = np.r_[
            0,
            np.cumsum(gaps)
        ]


        for i in range(
            WINDOW_SIZE - 1,
            len(group) - max_horizon
        ):

            first = i - WINDOW_SIZE + 1
            last = i + max_horizon

            # Reject sequences with missing candles
            if (
                gap_prefix[last + 1]
                != gap_prefix[first + 1]
            ):
                continue

            window = features[
                first:i + 1
            ]

            if not np.isfinite(window).all():
                continue

            # Entry at next candle opening
            entry_open = opens[i + 1]

            # Future returns for all three horizons
            targets = np.array(
                [
                    closes[i + h] / entry_open - 1
                    for h in HORIZONS
                ],
                dtype=np.float32
            )

            if not np.isfinite(targets).all():
                continue

            X.append(window)
            y.append(targets)
            sessions.append(session)

            # Current candle must be closed
            decision_time = (
                times.iloc[i]
                + pd.Timedelta(minutes=5)
            )

            decision_times.append(
                decision_time.isoformat()
            )

            entry_times.append(
                times.iloc[i + 1].isoformat()
            )

            entry_opens.append(entry_open)

            for h in HORIZONS:

                exit_time = (
                    times.iloc[i + h]
                    + pd.Timedelta(minutes=5)
                )

                exit_times[h].append(
                    exit_time.isoformat()
                )

                exit_closes[h].append(
                    closes[i + h]
                )

    if not X:
        raise ValueError(
            "No valid sequences found"
        )

    # Save execution metadata for future backtests
    metadata = {
        "decision_time": np.asarray(
            decision_times, dtype="U32"
        ),
        "entry_time": np.asarray(
            entry_times, dtype="U32"
        ),
        "entry_open": np.asarray(
            entry_opens, dtype=np.float64
        ),
    }

    for h in HORIZONS:

        metadata[f"exit_time_{h}"] = np.asarray(
            exit_times[h], dtype="U32"
        )

        metadata[f"exit_close_{h}"] = np.asarray(
            exit_closes[h], dtype=np.float64
        )

    return (
        np.stack(X).astype(np.float32),
        np.stack(y).astype(np.float32),
        np.asarray(sessions, dtype="U10"),
        metadata
    )


# ============================================================
# 6. SPLIT AND NORMALIZE
# ============================================================

def split_and_normalize(
    X, y, sessions, metadata
):

    days = np.unique(sessions)

    train_end = int(len(days) * 0.70)
    val_end = int(len(days) * 0.85)

    train_days = days[:train_end]
    val_days = days[train_end:val_end]
    test_days = days[val_end:]

    if not all(
        len(part)
        for part in (
            train_days, val_days, test_days
        )
    ):
        raise ValueError(
            "Not enough trading sessions"
        )

    masks = {
        "train": np.isin(
            sessions, train_days
        ),
        "val": np.isin(
            sessions, val_days
        ),
        "test": np.isin(
            sessions, test_days
        ),
    }

    # Fit scaler ONLY on training samples
    mean = X[masks["train"]].mean(
        axis=(0, 1),
        keepdims=True
    )

    std = X[masks["train"]].std(
        axis=(0, 1),
        keepdims=True
    )

    std = np.where(
        std < 1e-8, 1.0, std
    )

    result = {
        "mean": mean,
        "std": std,
        "features": np.asarray(
            FEATURES, dtype="U32"
        ),
        "horizons_bars": np.asarray(
            HORIZONS, dtype=np.int32
        ),
        "window_size": np.int32(WINDOW_SIZE),
        "train_days": train_days,
        "val_days": val_days,
        "test_days": test_days,
    }

    for name, mask in masks.items():

        result[f"X_{name}"] = (
            (X[mask] - mean) / std
        ).astype(np.float32)

        result[f"y_{name}"] = y[mask]

        result[f"sessions_{name}"] = (
            sessions[mask]
        )

        for field, values in metadata.items():

            result[f"{field}_{name}"] = (
                values[mask]
            )

    return result


# ============================================================
# 7. MAIN FUNCTION
# ============================================================

def main():

    df = load_data()

    print("Original dataset:", df.shape)
    print("Trading sessions:", df["session"].nunique())

    df = create_features(df)

    X, y, sessions, metadata = create_sequences(df)

    print("\nFeatures:", len(FEATURES))
    print("Sequences:", X.shape)
    print("Targets:", y.shape)

    data = split_and_normalize(
        X, y, sessions, metadata
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        OUTPUT_PATH, **data
    )

    print("\n========== V4 DATASET ==========")

    for part in ("train", "val", "test"):

        print(
            f"{part.upper()}: "
            f"X={data[f'X_{part}'].shape}, "
            f"y={data[f'y_{part}'].shape}"
        )

        print(
            "Dates:",
            data[f"{part}_days"][0],
            "to",
            data[f"{part}_days"][-1]
        )

    print("\nSaved to:", OUTPUT_PATH)


# ============================================================
# 8. MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
