
import hashlib

from pathlib import Path

import pandas as pd

from src.ingestion.market_data import MarketDataStore


# 1. Configuration

RAW = Path(
    "data/raw/intel_1m_alpaca_sip_v5.csv"
)

REGULAR = Path(
    "data/processed/intel_1m_regular_v5.csv"
)

OUTPUT = Path(
    "data/operational/v5/market_data/1m"
)

CHUNK_SIZE = 25000

TIMEZONE = "America/New_York"


# 2. File integrity

def sha256(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


# 3. Load validated regular-market timestamps

def load_regular_timestamps():

    df = pd.read_csv(
        REGULAR,
        usecols=["timestamp"]
    )

    timestamps = pd.DatetimeIndex(
        pd.to_datetime(
            df["timestamp"],
            utc=True
        )
    )

    if timestamps.has_duplicates:
        raise ValueError("Duplicate regular timestamps")

    if not timestamps.is_monotonic_increasing:
        raise ValueError("Unsorted regular timestamps")

    return timestamps


# 4. Bootstrap

if __name__ == "__main__":

    if not RAW.exists() or not REGULAR.exists():
        raise FileNotFoundError("Historical source missing")

    if list(OUTPUT.glob("session=*/INTC.csv")) if OUTPUT.exists() else False:
        raise FileExistsError(
            "Operational storage is not empty"
        )

    print("========== BOOTSTRAP V5 ==========")

    raw_hash_before = sha256(RAW)

    allowed_timestamps = load_regular_timestamps()

    allowed = set(allowed_timestamps)

    print("Expected regular candles:", len(allowed))

    store = MarketDataStore(
        root=OUTPUT
    )

    total_inserted = 0

    total_duplicates = 0

    total_raw = 0

    # 5. Read raw Alpaca data incrementally

    for chunk in pd.read_csv(
        RAW,
        chunksize=CHUNK_SIZE
    ):

        total_raw += len(chunk)

        chunk["timestamp"] = pd.to_datetime(
            chunk["timestamp"],
            utc=True
        )

        # Keep only previously validated RTH timestamps

        regular = chunk.loc[
            chunk["timestamp"].isin(allowed)
        ].copy()

        if regular.empty:
            continue

        result = store.append_bars(
            regular
        )

        total_inserted += result["inserted"]

        total_duplicates += result["duplicates"]

        print(
            f"Inserted: {total_inserted:,} | "
            f"Duplicates: {total_duplicates:,}",
            flush=True
        )

    # 6. Verify global counts

    assert total_raw == 201850

    assert total_inserted == len(allowed)

    assert total_duplicates == 0

    # 7. Verify sessions

    sessions = sorted(
        set(
            allowed_timestamps
            .tz_convert(TIMEZONE)
            .strftime("%Y-%m-%d")
        )
    )

    assert len(sessions) == 518

    stored_timestamps = []

    for session in sessions:

        frame = store.load_session(session)

        assert not frame.empty

        assert not frame["timestamp"].duplicated().any()

        stored_timestamps.extend(
            frame["timestamp"].tolist()
        )

    stored = pd.DatetimeIndex(
        pd.to_datetime(
            stored_timestamps,
            utc=True
        )
    )

    assert len(stored) == len(allowed)

    assert stored.is_monotonic_increasing

    assert set(stored) == allowed

    # 8. Verify final timestamp

    expected_last = pd.Timestamp(
        "2026-11-25T20:59:00Z"
    )

    assert store.last_timestamp() == expected_last

    # 9. Ensure historical source remains unchanged

    raw_hash_after = sha256(RAW)

    assert raw_hash_before == raw_hash_after

    # 10. Final report

    print("\n========== FINAL BOOTSTRAP REPORT ==========")

    print("Raw candles read:", total_raw)

    print("Regular candles inserted:", total_inserted)

    print("Duplicates:", total_duplicates)

    print("Trading sessions:", len(sessions))

    print("Partitions:", len(sessions))

    print("First timestamp:", stored.min())

    print("Last timestamp:", stored.max())

    print("Stored candles:", len(stored))

    print("Raw source unchanged:", raw_hash_before == raw_hash_after)

    print("Data integrity: PASSED")

    print("Output:", OUTPUT.resolve())
