
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal


# 1. Configuration

DATA_DAILY = Path("data/raw/intel_daily_yahoo_v5.csv")

DATA_5M = Path("data/processed/intel_5m_regular_v5.csv")

OUTPUT = Path("data/processed/intel_5m_daily_context_v5.csv")

TIMEZONE = "America/New_York"

FEATURES = [
    "daily_return",
    "daily_momentum_5",
    "daily_momentum_20",
    "daily_volatility_20",
    "daily_rsi_14",
    "daily_ema_gap_50",
    "daily_relative_volume"
]


# 2. Load datasets

def load_data():

    daily = pd.read_csv(DATA_DAILY)

    daily["date"] = pd.to_datetime(
        daily["date"]
    ).astype("datetime64[ns]")

    daily = daily.set_index("date").sort_index()

    intraday = pd.read_csv(DATA_5M)

    intraday["timestamp"] = pd.to_datetime(
        intraday["timestamp"],
        utc=True
    )

    intraday["session"] = (
        intraday["timestamp"]
        .dt.tz_convert(TIMEZONE)
        .dt.tz_localize(None)
        .dt.normalize()
        .astype("datetime64[ns]")
    )

    intraday = intraday.sort_values("timestamp")

    assert not daily.index.has_duplicates
    assert not intraday["timestamp"].duplicated().any()

    return daily, intraday


# 3. Daily feature engineering

def build_daily_features(daily):

    close = daily["close"]
    volume = daily["volume"]

    features = pd.DataFrame(index=daily.index)

    # Daily return
    features["daily_return"] = close.pct_change(
        fill_method=None
    )

    # Momentum
    features["daily_momentum_5"] = close.pct_change(
        periods=5,
        fill_method=None
    )

    features["daily_momentum_20"] = close.pct_change(
        periods=20,
        fill_method=None
    )

    # Volatility
    features["daily_volatility_20"] = (
        features["daily_return"]
        .rolling(20)
        .std(ddof=0)
    )

    # RSI using rolling averages
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    denominator = avg_gain + avg_loss

    rsi = 100 * avg_gain / denominator

    features["daily_rsi_14"] = rsi.mask(
        denominator == 0,
        50
    )

    # Exponential moving average
    ema_50 = close.ewm(
        span=50,
        adjust=False,
        min_periods=50
    ).mean()

    features["daily_ema_gap_50"] = close / ema_50 - 1

    # Relative volume against previous 20 sessions
    volume_mean = volume.shift(1).rolling(20).mean()

    features["daily_relative_volume"] = volume / volume_mean

    return features


# 4. Causal temporal join

def merge_datasets(intraday, features):

    features = (
        features
        .rename_axis("daily_source_date")
        .reset_index()
    )

    merged = pd.merge_asof(
        intraday.sort_values("session", kind="stable"),
        features.sort_values("daily_source_date"),
        left_on="session",
        right_on="daily_source_date",
        direction="backward",
        allow_exact_matches=False
    )

    return merged.sort_values(
        "timestamp"
    ).reset_index(drop=True)


# 5. Verification

def verify_dataset(merged, intraday, daily):

    assert len(merged) == len(intraday)

    assert not merged["timestamp"].duplicated().any()

    assert merged["timestamp"].is_monotonic_increasing

    assert merged["daily_source_date"].notna().all()

    assert (
        merged["daily_source_date"] < merged["session"]
    ).all(), "Lookahead bias detected"

    assert np.isfinite(
        merged[FEATURES].to_numpy()
    ).all()

    # Verify calendar coverage and previous session

    calendar = mcal.get_calendar("NASDAQ")

    schedule = calendar.schedule(
        start_date="2024-01-01",
        end_date=merged["session"].max()
    )

    sessions = pd.DatetimeIndex(
        schedule.index
    ).astype("datetime64[ns]")

    missing = sessions.difference(daily.index)

    assert len(missing) == 0, missing

    previous_sessions = pd.Series(
        sessions,
        index=sessions
    ).shift(1)

    expected_sources = previous_sessions.reindex(
        merged["session"]
    )

    assert np.array_equal(
        merged["daily_source_date"].to_numpy(),
        expected_sources.to_numpy()
    )

    # Daily features must remain constant within a session

    assert (
        merged.groupby("session")[FEATURES]
        .nunique()
        .eq(1)
        .all()
        .all()
    )

    # Verify that removing future data does not
    # change the features of previous sessions

    daily_rows = merged.groupby("session").first()

    test_positions = [
        0,
        len(daily_rows) // 2,
        len(daily_rows) - 1
    ]

    for position in test_positions:

        row = daily_rows.iloc[position]

        source_date = row["daily_source_date"]

        historical_data = daily.loc[:source_date]

        historical_features = build_daily_features(
            historical_data
        ).iloc[-1]

        np.testing.assert_allclose(
            row[FEATURES].to_numpy(dtype=float),
            historical_features.to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-12
        )

    print("\nAll temporal leakage tests passed.")


# 6. Main

if __name__ == "__main__":

    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} already exists")

    daily, intraday = load_data()

    daily_features = build_daily_features(daily)

    merged = merge_datasets(
        intraday,
        daily_features
    )

    verify_dataset(
        merged,
        intraday,
        daily
    )

    print("\n========== V5 DAILY CONTEXT ==========")

    print("Daily historical candles:", len(daily))
    print("Intraday candles:", len(merged))
    print("Trading sessions:", merged["session"].nunique())
    print("New daily features:", len(FEATURES))

    print(
        "Missing feature values:",
        merged[FEATURES].isna().sum().sum()
    )

    print("\nFeature statistics:")

    print(merged[FEATURES].describe().T)

    print("\nFirst observations:")

    print(
        merged[
            ["timestamp", "session", "daily_source_date"]
            + FEATURES
        ].head(3).to_string(index=False)
    )

    print("\nLast observations:")

    print(
        merged[
            ["timestamp", "session", "daily_source_date"]
        ].tail(3).to_string(index=False)
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    merged.to_csv(OUTPUT, index=False, mode="x")

    print(f"\nDataset saved to: {OUTPUT}")
