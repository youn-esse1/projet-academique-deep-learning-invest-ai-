import hashlib
from pathlib import Path

import pandas as pd

from src.ingestion.market_data import MarketDataStore
from src.ingestion.market_calendar import MarketCalendar
from src.ingestion.aggregator import FiveMinuteAggregator
from src.ingestion.feature_engine import FeatureEngine
from src.ingestion.daily_store import YahooDailyStore
from src.ingestion.incremental_ingestion import (
    IncrementalMarketDataIngestion,
)

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw/intel_1m_alpaca_sip_v5.csv"
DAILY = ROOT / "data/raw/intel_daily_yahoo_v5.csv"

SESSION = "2026-11-25"
AS_OF = pd.Timestamp("2026-11-25T20:00:00Z")


def file_hash(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class FakeAlpacaClient:

    def __init__(self, bars):
        self.bars = bars.copy()

    def fetch_since(
        self,
        last_timestamp,
        end=None,
        overlap_minutes=1,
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


def forbidden_download(start, end):
    raise AssertionError("Unexpected Yahoo API request")


def prepare_pipeline(root):

    root = Path(root)
    calendar = MarketCalendar()

    raw = pd.read_csv(RAW)

    raw["timestamp"] = pd.to_datetime(
        raw["timestamp"], utc=True
    )

    dates = (
        raw["timestamp"]
        .dt.tz_convert("America/New_York")
        .dt.strftime("%Y-%m-%d")
    )

    session_raw = raw.loc[dates.eq(SESSION)].copy()

    seed, _ = calendar.filter_regular_minutes(
        session_raw,
        as_of=AS_OF,
    )

    assert len(seed) == 330

    minute_store = MarketDataStore(root=root / "1m")

    aggregator = FiveMinuteAggregator(
        minute_store,
        output_root=root / "5m",
    )

    assert minute_store.append_bars(seed)["inserted"] == 330

    fake_alpaca = FakeAlpacaClient(session_raw)

    daily_store = YahooDailyStore(
        source=DAILY,
        path=root / "daily" / "INTC.csv",
        fetch=forbidden_download,
    )

    pipeline = IncrementalMarketDataIngestion(
        alpaca_client=fake_alpaca,
        minute_store=minute_store,
        calendar=calendar,
        aggregator=aggregator,
        feature_engine=FeatureEngine(),
        daily_path=DAILY,
        daily_store=daily_store,
    )

    return pipeline, session_raw
