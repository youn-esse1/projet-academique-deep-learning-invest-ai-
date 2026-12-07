
import tempfile

import pandas as pd

from pathlib import Path

from src.ingestion.market_data import (
    MarketDataStore,
    DataConflictError
)


def create_bars():

    timestamps = pd.date_range(
        start="2026-11-25 20:55:00+00:00",
        periods=5,
        freq="1min"
    )

    return pd.DataFrame({

        "symbol": ["INTC"] * 5,

        "timestamp": timestamps,

        "open": [53.79, 53.815, 53.860, 54.275, 54.425],

        "high": [53.820, 53.865, 54.280, 54.435, 55.000],

        "low": [53.560, 53.750, 53.775, 54.250, 54.310],

        "close": [53.815, 53.860, 54.275, 54.425, 54.470],

        "volume": [465738, 332194, 800118, 951251, 2120751],

        "trade_count": [100, 110, 120, 130, 140],

        "vwap": [53.80, 53.84, 54.10, 54.35, 54.70]
    })


if __name__ == "__main__":

    with tempfile.TemporaryDirectory() as temp:

        store = MarketDataStore(
            root=Path(temp) / "market_data"
        )

        bars = create_bars()

        # TEST 1: Initial insertion

        result = store.append_bars(
            bars.iloc[:3]
        )

        assert result["inserted"] == 3
        assert result["duplicates"] == 0

        print("Initial insertion: PASSED")

        # TEST 2: Incremental insertion with overlap

        result = store.append_bars(
            bars.iloc[2:]
        )

        assert result["inserted"] == 2
        assert result["duplicates"] == 1

        print("Incremental insertion: PASSED")

        # TEST 3: Verify final session

        stored = store.load_session(
            "2026-11-25"
        )

        assert len(stored) == 5

        assert not stored["timestamp"].duplicated().any()

        print("Session integrity: PASSED")

        # TEST 4: Last timestamp

        expected = pd.Timestamp(
            "2026-11-25 20:59:00+00:00"
        )

        assert store.last_timestamp() == expected

        print("Last timestamp tracking: PASSED")

        # TEST 5: Idempotent re-ingestion

        result = store.append_bars(bars)

        assert result["inserted"] == 0
        assert result["duplicates"] == 5

        print("Idempotent ingestion: PASSED")

        # TEST 6: Detect conflicting candle

        conflicting = bars.iloc[[3]].copy()

        conflicting.loc[
            conflicting.index[0],
            "close"
        ] += 0.01

        try:

            store.append_bars(conflicting)

        except DataConflictError:

            print("Conflicting candle detection: PASSED")

        else:

            raise AssertionError(
                "Conflicting candle was accepted"
            )

        # Verify existing data was preserved

        after = store.load_session(
            "2026-11-25"
        )

        pd.testing.assert_frame_equal(
            stored,
            after
        )

        print("Conflict preservation: PASSED")

        # TEST 7: Reject duplicate incoming timestamps

        duplicated = pd.concat(
            [bars.iloc[[0]], bars.iloc[[0]]],
            ignore_index=True
        )

        try:

            store.append_bars(duplicated)

        except ValueError:

            print("Duplicate input rejection: PASSED")

        else:

            raise AssertionError(
                "Duplicate input was accepted"
            )

        # TEST 8: Protect historical directories

        try:

            MarketDataStore(
                root="data/raw/v5_test"
            )

        except ValueError:

            print("Historical directory protection: PASSED")

        else:

            raise AssertionError(
                "Protected directory was accepted"
            )

        print("\nAll MarketDataStore tests passed.")
        print("No historical datasets were modified.")
