
import hashlib
import tempfile

from pathlib import Path

import pandas as pd

from src.ingestion.market_data import MarketDataStore
from src.ingestion.market_calendar import MarketCalendar
from src.ingestion.aggregator import FiveMinuteAggregator
from src.ingestion.feature_engine import (
    FeatureEngine,
    IncompleteSessionError
)
from src.ingestion.daily_store import YahooDailyStore
from src.ingestion.incremental_ingestion import (
    IncrementalMarketDataIngestion
)


RAW = Path(
    "data/raw/intel_1m_alpaca_sip_v5.csv"
)

DAILY = Path(
    "data/raw/intel_daily_yahoo_v5.csv"
)

SESSION = "2026-11-25"

AS_OF = pd.Timestamp(
    "2026-11-25T20:00:00Z"
)


# 1. Verify historical file integrity

def file_hash(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


# 2. Fake Alpaca client

class FakeAlpacaClient:

    def __init__(self, bars):

        self.bars = bars.copy()

    def fetch_since(
        self,
        last_timestamp,
        end=None,
        overlap_minutes=1
    ):

        start = (
            pd.Timestamp(last_timestamp)
            - pd.Timedelta(minutes=overlap_minutes)
        )

        end = pd.Timestamp(end)

        return self.bars.loc[
            (self.bars["timestamp"] >= start)
            & (self.bars["timestamp"] < end)
        ].copy()


# 3. Prevent real Yahoo API requests

def forbidden_download(start, end):

    raise AssertionError(
        "Unexpected Yahoo API request"
    )


# 4. Prepare isolated test pipeline

def prepare_pipeline(root):

    calendar = MarketCalendar()

    raw = pd.read_csv(RAW)

    raw["timestamp"] = pd.to_datetime(
        raw["timestamp"],
        utc=True
    )

    dates = (
        raw["timestamp"]
        .dt.tz_convert("America/New_York")
        .dt.strftime("%Y-%m-%d")
    )

    session_raw = raw.loc[
        dates.eq(SESSION)
    ].copy()

    seed, _ = calendar.filter_regular_minutes(
        session_raw,
        as_of=AS_OF
    )

    assert len(seed) == 330

    print("Historical seed preparation: PASSED")

    minute_store = MarketDataStore(
        root=root / "1m"
    )

    aggregator = FiveMinuteAggregator(
        minute_store,
        output_root=root / "5m"
    )

    assert minute_store.append_bars(
        seed
    )["inserted"] == 330

    fake_alpaca = FakeAlpacaClient(
        session_raw
    )

    daily_store = YahooDailyStore(
        source=DAILY,
        path=root / "daily" / "INTC.csv",
        fetch=forbidden_download
    )

    pipeline = IncrementalMarketDataIngestion(

        alpaca_client=fake_alpaca,

        minute_store=minute_store,

        calendar=calendar,

        aggregator=aggregator,

        feature_engine=FeatureEngine(),

        daily_path=DAILY,

        daily_store=daily_store
    )

    return pipeline, session_raw


if __name__ == "__main__":

    original_hashes = {
        path: file_hash(path)
        for path in (RAW, DAILY)
    }

    with tempfile.TemporaryDirectory() as temp:

        pipeline, session_raw = prepare_pipeline(
            Path(temp)
        )

        # TEST 1: Incremental ingestion

        result = pipeline.run_once(
            as_of=AS_OF
        )

        assert result["status"] == "PROCESSED"

        assert result["raw_candles"] == 2

        assert result["regular_candles"] == 2

        assert result["inserted_candles"] == 0

        assert result["duplicate_candles"] == 2

        assert result["processed_sessions"] == [
            SESSION
        ]

        print("Incremental ingestion: PASSED")

        # TEST 2: YahooDailyStore integration

        assert pipeline.daily_store.path.is_file()

        features = result["current_features"]

        assert len(features) == 66

        assert int(
            features["features_ready"].sum()
        ) == 52

        assert features["bar_end"].iloc[-1] == AS_OF

        assert pd.to_datetime(
            features["daily_source_date"]
        ).eq(
            pd.Timestamp("2026-11-24")
        ).all()

        print("YahooDailyStore integration: PASSED")

        # TEST 3: Model input validation

        assert result["signal_reason"] == "READY"

        assert result["model_input"].shape == (
            16, 19
        )

        assert result["model_input"].dtype.name == "float32"

        assert result["model_input"][-12:].shape == (
            12, 19
        )

        print("TCN and GRU model inputs: PASSED")

        # TEST 4: Persisted future candle exclusion

        earlier = pipeline.aggregator.aggregate_session(

            SESSION,

            as_of=AS_OF - pd.Timedelta(minutes=5),

            persist=True
        )

        assert len(earlier) == 65

        assert earlier["bar_end"].max() == (
            AS_OF - pd.Timedelta(minutes=5)
        )

        print("Persisted future candle exclusion: PASSED")

        # TEST 5: Missing minute before persistence

        pipeline.alpaca.bars = session_raw.loc[
            session_raw["timestamp"] != AS_OF
        ].copy()

        try:

            pipeline.run_once(
                as_of=AS_OF + pd.Timedelta(minutes=1)
            )

        except IncompleteSessionError:

            assert len(
                pipeline.minute_store.load_session(
                    SESSION
                )
            ) == 330

            print("Missing minute before persistence: PASSED")

        else:

            raise AssertionError(
                "Missing minute accepted"
            )

        finally:

            pipeline.alpaca.bars = session_raw.copy()

        # TEST 6: Retry with missing minute available

        second = pipeline.run_once(
            as_of=AS_OF + pd.Timedelta(minutes=1)
        )

        assert second["inserted_candles"] == 1

        assert second["model_input"] is None

        assert second["signal_reason"] == (
            "NOT_5M_BOUNDARY"
        )

        print("5m signal boundary protection: PASSED")

        # TEST 7: Prediction horizon protection

        third = pipeline.run_once(
            as_of=AS_OF + pd.Timedelta(minutes=5)
        )

        assert third["inserted_candles"] == 4

        assert third["model_input"] is None

        assert third["signal_reason"] == (
            "INSUFFICIENT_TIME_TO_CLOSE"
        )

        print("Prediction horizon protection: PASSED")

    # TEST 8: Historical dataset preservation

    for path, original in original_hashes.items():

        assert file_hash(path) == original

    print("\nAll IncrementalMarketDataIngestion tests passed.")

    print("No real API request was made.")

    print("No historical dataset was modified.")
