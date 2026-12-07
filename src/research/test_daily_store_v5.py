
import hashlib
import tempfile

from pathlib import Path

import pandas as pd

from src.ingestion.daily_store import YahooDailyStore


SOURCE = Path("data/raw/intel_daily_yahoo_v5.csv")


def file_hash(path):

    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


if __name__ == "__main__":

    original_hash = file_hash(SOURCE)

    full = pd.read_csv(SOURCE)

    full["date"] = pd.to_datetime(full["date"])

    # Fake Yahoo downloader using known historical data

    calls = []

    def fake_download(start, end):

        calls.append((start, end))

        return full.loc[
            (full["date"] >= pd.Timestamp(start))
            & (full["date"] < pd.Timestamp(end))
        ].copy()

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp)

        seed = root / "seed.csv"

        full.loc[
            full["date"] <= pd.Timestamp("2026-11-23")
        ].to_csv(seed, index=False)

        store = YahooDailyStore(
            source=seed,
            path=root / "operational" / "INTC.csv",
            fetch=fake_download
        )

        # TEST 1: Incremental update

        history = store.refresh_for_session(
            "2026-11-25",
            as_of="2026-11-25T14:30:00Z"
        )

        assert history["date"].max() == pd.Timestamp(
            "2026-11-24"
        )

        assert len(calls) == 1

        print("Incremental daily update: PASSED")

        # TEST 2: Idempotent update

        repeated = store.refresh_for_session(
            "2026-11-25",
            as_of="2026-11-25T14:30:00Z"
        )

        pd.testing.assert_frame_equal(history, repeated)

        assert len(calls) == 1

        print("Idempotent daily update: PASSED")

        # TEST 3: Thanksgiving holiday

        history = store.refresh_for_session(
            "2026-11-27",
            as_of="2026-11-27T05:00:00Z"
        )

        assert history["date"].max() == pd.Timestamp(
            "2026-11-25"
        )

        assert len(calls) == 2

        print("Holiday-aware daily update: PASSED")

        # TEST 4: Historical context after newer data exists

        earlier = store.refresh_for_session(
            "2026-11-25",
            as_of="2026-11-25T14:30:00Z"
        )

        assert earlier["date"].max() == pd.Timestamp(
            "2026-11-24"
        )

        print("Future daily data exclusion: PASSED")

        # TEST 5: Reject an unfinished previous session

        try:

            store.refresh_for_session(
                "2026-11-25",
                as_of="2026-11-24T19:00:00Z"
            )

        except ValueError:

            print("Incomplete daily candle rejection: PASSED")

        else:

            raise AssertionError("Incomplete session accepted")

        # TEST 6: Missing data from the provider

        def incomplete_download(start, end):

            result = fake_download(start, end)

            return result.iloc[:-1]

        incomplete_store = YahooDailyStore(
            source=seed,
            path=root / "incomplete" / "INTC.csv",
            fetch=incomplete_download
        )

        try:

            incomplete_store.refresh_for_session(
                "2026-11-25",
                as_of="2026-11-25T14:30:00Z"
            )

        except ValueError:

            assert not incomplete_store.path.exists()

            print("Missing daily candle rejection: PASSED")

        else:

            raise AssertionError("Missing daily candle accepted")

    # TEST 7: Original dataset preservation

    assert file_hash(SOURCE) == original_hash

    print("Original historical dataset preservation: PASSED")

    print("\nAll YahooDailyStore tests passed.")
    print("No real Yahoo Finance request was made.")
