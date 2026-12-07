
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal


# 1. Configuration

DATA = Path(
    "data/processed/intel_5m_daily_context_v5.csv"
)

OUTPUT = Path(
    "data/processed/intel_features_v5.csv"
)

INTRADAY_FEATURES = [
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
    "session_progress"
]

DAILY_FEATURES = [
    "daily_return",
    "daily_momentum_5",
    "daily_momentum_20",
    "daily_volatility_20",
    "daily_rsi_14",
    "daily_ema_gap_50",
    "daily_relative_volume"
]

FEATURES = INTRADAY_FEATURES + DAILY_FEATURES


# 2. Load data

def load_data():

    df = pd.read_csv(DATA)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True
    )

    df["session"] = pd.to_datetime(df["session"])

    df["daily_source_date"] = pd.to_datetime(
        df["daily_source_date"]
    )

    df = df.sort_values("timestamp").reset_index(drop=True)

    assert not df["timestamp"].duplicated().any()

    assert (
        df["daily_source_date"] < df["session"]
    ).all()

    return df


# 3. Compute features for one trading session

def build_session_features(df, market_open, market_close):

    df = df.copy()

    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_price = df["open"]
    volume = df["volume"]

    # Price return
    df["return_1"] = close.pct_change(fill_method=None)

    # Candle body
    df["candle_body"] = (close - open_price) / open_price

    # Candle range
    df["range_pct"] = (high - low) / open_price

    # Close location
    price_range = high - low

    df["close_location"] = (
        (close - low) / price_range.replace(0, np.nan)
    ).fillna(0.5)

    # Logarithmic volume
    df["log_volume"] = np.log1p(volume)

    # Relative volume
    previous_volume = volume.shift(1).rolling(12).mean()

    df["relative_volume_12"] = (
        volume / previous_volume.replace(0, np.nan)
    )

    # Momentum
    df["momentum_6"] = close.pct_change(
        periods=6,
        fill_method=None
    )

    # Volatility
    df["volatility_12"] = (
        df["return_1"].rolling(12).std(ddof=0)
    )

    # RSI
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    denominator = avg_gain + avg_loss

    df["rsi_14"] = (
        100 * avg_gain / denominator
    ).mask(denominator == 0, 50)

    # Average True Range
    previous_close = close.shift(1)

    true_range = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs()
    ], axis=1).max(axis=1)

    atr_14 = true_range.rolling(14).mean()

    df["atr_14_pct"] = atr_14 / close

    # EMA gap
    ema_12 = close.ewm(
        span=12,
        adjust=False,
        min_periods=12
    ).mean()

    df["ema_gap_12"] = close / ema_12 - 1

    # A 5m candle becomes available at its closing time
    df["bar_end"] = df["timestamp"] + pd.Timedelta(minutes=5)

    # Session progress using official market hours
    session_duration = (
        market_close - market_open
    ).total_seconds()

    elapsed = (
        df["bar_end"] - market_open
    ).dt.total_seconds()

    df["session_progress"] = elapsed / session_duration

    # Mark observations with all features available
    df["features_ready"] = np.isfinite(
        df[FEATURES].to_numpy(dtype=float)
    ).all(axis=1)

    return df


# 4. Build features session by session

def build_features(data, schedule):

    frames = []

    for session, group in data.groupby("session"):

        market_open = schedule.loc[session, "market_open"]
        market_close = schedule.loc[session, "market_close"]

        expected = pd.date_range(
            start=market_open,
            end=market_close,
            freq="5min",
            inclusive="left"
        )

        actual = pd.DatetimeIndex(group["timestamp"])

        assert len(actual) == len(expected)
        assert (actual == expected).all()

        features = build_session_features(
            group,
            market_open,
            market_close
        )

        frames.append(features)

    return pd.concat(frames, ignore_index=True)


# 5. Verify causality

def verify_features(data, features, schedule):

    assert len(data) == len(features)

    assert not features["timestamp"].duplicated().any()

    assert features["timestamp"].is_monotonic_increasing

    assert features["session_progress"].between(0, 1).all()

    assert features["close_location"].between(0, 1).all()

    assert (
        features["daily_source_date"] < features["session"]
    ).all()

    valid = features.loc[features["features_ready"]]

    assert not valid.empty

    assert np.isfinite(
        valid[FEATURES].to_numpy(dtype=float)
    ).all()

    assert valid["rsi_14"].between(0, 100).all()

    # No return calculated across two trading sessions
    first_rows = features.groupby("session").head(1)

    assert first_rows["return_1"].isna().all()

    # Final candle must correspond to market close
    final_rows = features.groupby("session").tail(1)

    assert np.allclose(
        final_rows["session_progress"],
        1.0
    )

    # Verify that removing future candles does not
    # modify previously computed features

    sessions = data["session"].unique()

    test_sessions = [
        sessions[0],
        sessions[len(sessions) // 2],
        sessions[-1]
    ]

    for session in test_sessions:

        original = data.loc[data["session"] == session]

        full = features.loc[features["session"] == session]

        prefix = original.iloc[:len(original) // 2]

        recomputed = build_session_features(
            prefix,
            schedule.loc[session, "market_open"],
            schedule.loc[session, "market_close"]
        )

        np.testing.assert_allclose(
            recomputed[FEATURES].to_numpy(dtype=float),
            full.iloc[:len(prefix)][FEATURES].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-12,
            equal_nan=True
        )

    print("\nAll intraday causality tests passed.")


# 6. Main

def main():
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} already exists")

    data = load_data()

    calendar = mcal.get_calendar("NASDAQ")

    schedule = calendar.schedule(
        start_date=data["session"].min(),
        end_date=data["session"].max()
    )

    features = build_features(data, schedule)

    verify_features(data, features, schedule)

    valid = features.loc[features["features_ready"]]

    print("\n========== V5 FEATURE REPORT ==========")

    print("Total candles:", len(features))
    print("Trading sessions:", features["session"].nunique())

    print("Intraday features:", len(INTRADAY_FEATURES))
    print("Daily features:", len(DAILY_FEATURES))
    print("Total features:", len(FEATURES))

    print("Ready candles:", len(valid))
    print("Warm-up candles:", len(features) - len(valid))

    print(
        "Missing values in ready features:",
        valid[FEATURES].isna().sum().sum()
    )

    print("\nFeature statistics:")

    print(valid[FEATURES].describe().T)

    print("\nFirst valid observation:")

    print(
        valid[
            ["timestamp", "bar_end"] + FEATURES
        ].head(1).T
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    features.to_csv(OUTPUT, index=False, mode="x")

    print(f"\nDataset saved to: {OUTPUT}")


if __name__ == '__main__':
    main()
