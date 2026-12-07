
import tempfile

import numpy as np
import pandas as pd

from pathlib import Path

from src.ingestion.market_data import MarketDataStore

from src.ingestion.aggregator import (
    FiveMinuteAggregator,
    MissingMinuteBarsError
)


MINUTE_ROOT = Path(
    "data/operational/v5/market_data/1m"
)

REFERENCE = Path(
    "data/processed/intel_5m_regular_v5.csv"
)

AS_OF = "2026-11-27T12:00:00+00:00"


if __name__ == "__main__":

    minute_store = MarketDataStore(
        root=MINUTE_ROOT
    )

    reference = pd.read_csv(REFERENCE)

    reference["timestamp"] = pd.to_datetime(
        reference["timestamp"],
        utc=True
    )

    reference = reference.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    sessions = sorted(

        reference["timestamp"]
        .dt.tz_convert("America/New_York")
        .dt.strftime("%Y-%m-%d")
        .unique()

    )

    print("========== HISTORICAL AGGREGATION ==========")

    print("Sessions:", len(sessions))

    all_frames = []

    with tempfile.TemporaryDirectory() as temp:

        aggregator = FiveMinuteAggregator(

            minute_store,

            output_root=Path(temp) / "five_minute"
        )

        # 1. Aggregate all 518 sessions

        for index, session in enumerate(sessions, start=1):

            result = aggregator.aggregate_session(
                session,
                as_of=AS_OF,
                persist=True
            )

            assert not result.empty

            all_frames.append(result)

            if index % 50 == 0:

                print(
                    f"Processed {index}/{len(sessions)} sessions"
                )

        combined = pd.concat(
            all_frames,
            ignore_index=True
        )

        combined = combined.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        # 2. Verify number of sessions and candles

        assert len(sessions) == 518

        assert len(combined) == 40224

        assert not combined["timestamp"].duplicated().any()

        assert combined["source_minutes"].eq(5).all()

        # 3. Compare timestamps

        np.testing.assert_array_equal(
            combined["timestamp"].to_numpy(),
            reference["timestamp"].to_numpy()
        )

        # 4. Compare all OHLCV values

        print("\n========== OHLCV ALIGNMENT ==========")

        for column in [
            "open",
            "high",
            "low",
            "close",
            "volume"
        ]:

            difference = (
                combined[column].to_numpy(dtype=float)
                - reference[column].to_numpy(dtype=float)
            )

            max_difference = np.abs(
                difference
            ).max()

            print(
                f"{column}: Max difference = "
                f"{max_difference}"
            )

            np.testing.assert_allclose(
                combined[column].to_numpy(dtype=float),
                reference[column].to_numpy(dtype=float),
                rtol=0,
                atol=1e-6
            )

        print("All five OHLCV columns match.")

        # 5. Verify regular and early-close sessions

        counts = combined.groupby(
            "session"
        ).size()

        assert counts.eq(78).sum() == 513

        assert counts.eq(42).sum() == 5

        print("\n========== SESSION AUDIT ==========")

        print("Normal sessions:", counts.eq(78).sum())

        print("Early-close sessions:", counts.eq(42).sum())

        # 6. Verify partial 5m candle is not emitted

        sample_session = "2026-11-25"

        partial = aggregator.aggregate_session(
            sample_session,
            as_of="2026-11-25T20:59:59+00:00",
            persist=False
        )

        assert (
            partial["timestamp"]
            .max()
            < pd.Timestamp("2026-11-25T20:55:00Z")
        )

        completed = aggregator.aggregate_session(
            sample_session,
            as_of="2026-11-25T21:00:00+00:00",
            persist=False
        )

        assert (
            completed["timestamp"].iloc[-1]
            == pd.Timestamp("2026-11-25T20:55:00Z")
        )

        print("Incomplete candle protection: PASSED")

        # 7. Verify missing minute rejection

        missing_store = MarketDataStore(
            root=Path(temp) / "missing_minutes"
        )

        timestamps = pd.date_range(
            "2026-11-25T20:55:00Z",
            periods=4,
            freq="1min"
        )

        missing_data = pd.DataFrame({

            "symbol": ["INTC"] * 4,

            "timestamp": timestamps,

            "open": [50.0] * 4,

            "high": [50.2] * 4,

            "low": [49.9] * 4,

            "close": [50.1] * 4,

            "volume": [1000] * 4
        })

        missing_store.append_bars(
            missing_data
        )

        missing_aggregator = FiveMinuteAggregator(
            missing_store,
            output_root=Path(temp) / "missing_5m"
        )

        try:

            missing_aggregator.aggregate_session(
                "2026-11-25",
                as_of="2026-11-25T21:00:00+00:00",
                persist=False
            )

        except MissingMinuteBarsError:

            print("Missing minute rejection: PASSED")

        else:

            raise AssertionError(
                "Incomplete 5m candle was accepted"
            )

        # 8. Verify idempotent persistence

        first = aggregator.aggregate_session(
            sample_session,
            as_of=AS_OF,
            persist=True
        )

        second = aggregator.aggregate_session(
            sample_session,
            as_of=AS_OF,
            persist=True
        )

        assert len(first) == len(second)

        pd.testing.assert_frame_equal(
            first.reset_index(drop=True),
            second.reset_index(drop=True)
        )

        print("Idempotent 5m persistence: PASSED")

        print("\n========== FINAL AGGREGATION REPORT ==========")

        print("Sessions:", len(sessions))

        print("1m candles:", 201120)

        print("5m candles:", len(combined))

        print("Early closes:", counts.eq(42).sum())

        print("OHLCV alignment: PASSED")

        print("All aggregator tests passed.")

        print("Temporary 5m test data will be removed.")
