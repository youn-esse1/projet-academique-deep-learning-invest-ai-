
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal


# 1. Configuration

DATA_1M = Path("data/raw/intel_1m_alpaca_sip_v5.csv")
DATA_5M = Path("data/raw/intel_5m_alpaca_sip.csv")

OUTPUT_1M = Path("data/processed/intel_1m_regular_v5.csv")
OUTPUT_5M = Path("data/processed/intel_5m_regular_v5.csv")

START = "2024-11-01"
END = "2026-11-25"


# 2. Load historical data

def load_data(path):

    df = pd.read_csv(path)

    df.columns = df.columns.str.lower().str.strip()

    df = df.rename(columns={"datetime": "timestamp"})

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True
    )

    df = df.set_index("timestamp").sort_index()

    assert not df.index.has_duplicates

    return df[["open", "high", "low", "close", "volume"]]


# 3. Generate official market timestamps

def get_expected_timestamps(frequency):

    calendar = mcal.get_calendar("NASDAQ")

    schedule = calendar.schedule(
        start_date=START,
        end_date=END
    )

    timestamps = []

    for _, session in schedule.iterrows():

        bars = pd.date_range(
            start=session["market_open"],
            end=session["market_close"],
            freq=frequency,
            inclusive="left"
        )

        timestamps.extend(bars)

    return pd.DatetimeIndex(timestamps)


# 4. Filter regular trading hours

def filter_regular_sessions(df, frequency):

    expected = get_expected_timestamps(frequency)

    missing = expected.difference(df.index)

    assert len(missing) == 0, "Missing regular candles"

    clean = df.loc[expected].copy()

    clean.index.name = "timestamp"

    assert len(clean) == len(expected)

    assert np.isfinite(clean.to_numpy()).all()

    print(f"\nTimeframe: {frequency}")
    print("Original candles:", len(df))
    print("Clean candles:", len(clean))
    print("Removed candles:", len(df) - len(clean))

    return clean


# 5. Compare 1m aggregation with 5m data

def verify_alignment(data_1m, data_5m):

    aggregated = data_1m.groupby(
        data_1m.index.floor("5min")
    ).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    })

    assert len(aggregated) == len(data_5m)

    assert aggregated.index.isin(data_5m.index).all()

    aggregated = aggregated.reindex(data_5m.index)

    print("\n========== ALIGNMENT ==========")

    for column in ["open", "high", "low", "close", "volume"]:

        difference = (
            aggregated[column] - data_5m[column]
        ).abs()

        print(f"{column}:")
        print("  Max difference:", difference.max())
        print("  Mismatches:", (difference > 1e-6).sum())

    np.testing.assert_allclose(
        aggregated[["open", "close"]].to_numpy(),
        data_5m[["open", "close"]].to_numpy(),
        rtol=0,
        atol=1e-6
    )

    print("\nOpen and Close alignment passed.")


# 6. Main

if __name__ == "__main__":

    if OUTPUT_1M.exists() or OUTPUT_5M.exists():
        raise FileExistsError("V5 output already exists")

    data_1m = load_data(DATA_1M)
    data_5m = load_data(DATA_5M)

    clean_1m = filter_regular_sessions(data_1m, "1min")
    clean_5m = filter_regular_sessions(data_5m, "5min")

    verify_alignment(clean_1m, clean_5m)

    OUTPUT_1M.parent.mkdir(parents=True, exist_ok=True)

    clean_1m.to_csv(OUTPUT_1M, mode="x")
    clean_5m.to_csv(OUTPUT_5M, mode="x")

    print("\nDatasets saved:")
    print(OUTPUT_1M)
    print(OUTPUT_5M)
