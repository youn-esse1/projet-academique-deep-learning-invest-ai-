
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal


# 1. Configuration

DATA_1M = Path("data/raw/intel_1m_alpaca_sip_v5.csv")

DATA_5M = Path("data/raw/intel_5m_alpaca_sip.csv")

RAW_CACHE = Path(
    "data/raw/snapshots/intel_1m_alpaca_v5_raw.csv"
)

TIMEZONE = "America/New_York"


# 2. Load timestamps

def load_timestamps(path):

    df = pd.read_csv(path)

    df.columns = df.columns.str.lower().str.strip()

    df = df.rename(columns={"datetime": "timestamp"})

    timestamps = pd.to_datetime(
        df["timestamp"],
        utc=True
    )

    return pd.DatetimeIndex(timestamps).sort_values()


# 3. Audit market sessions

def audit_sessions():

    timestamps_1m = load_timestamps(DATA_1M)
    timestamps_5m = load_timestamps(DATA_5M)
    raw_timestamps = load_timestamps(RAW_CACHE)

    calendar = mcal.get_calendar("NASDAQ")

    schedule = calendar.schedule(
        start_date="2024-11-01",
        end_date="2026-11-25"
    )

    expected_1m = []
    expected_5m = []

    print("\n========== SESSION AUDIT ==========")

    for date, session in schedule.iterrows():

        market_open = session["market_open"]
        market_close = session["market_close"]

        minutes = pd.date_range(
            start=market_open,
            end=market_close,
            freq="1min",
            inclusive="left"
        )

        candles_5m = pd.date_range(
            start=market_open,
            end=market_close,
            freq="5min",
            inclusive="left"
        )

        expected_1m.extend(minutes)
        expected_5m.extend(candles_5m)

        missing = minutes.difference(timestamps_1m)

        early_close = len(minutes) < 390

        if early_close or len(missing) > 0:

            print(
                f"{date.date()} | "
                f"Expected: {len(minutes)} | "
                f"Missing: {len(missing)} | "
                f"Early close: {early_close}"
            )

    expected_1m = pd.DatetimeIndex(expected_1m)
    expected_5m = pd.DatetimeIndex(expected_5m)

    missing_1m = expected_1m.difference(timestamps_1m)

    missing_5m = expected_5m.difference(timestamps_5m)

    outside_1m = timestamps_1m.difference(expected_1m)

    outside_5m = timestamps_5m.difference(expected_5m)

    recoverable = missing_1m.intersection(raw_timestamps)

    print("\n========== FINAL AUDIT ==========")

    print("Expected trading sessions:", len(schedule))

    print("Expected 1m candles:", len(expected_1m))

    print("Missing regular 1m candles:", len(missing_1m))

    print("Missing regular 5m candles:", len(missing_5m))

    print("Outside regular hours - 1m:", len(outside_1m))

    print("Outside regular hours - 5m:", len(outside_5m))

    print("Recoverable from raw cache:", len(recoverable))

    print("\nFirst missing regular timestamps:")

    print(missing_1m[:10].tz_convert(TIMEZONE))


if __name__ == "__main__":

    audit_sessions()
