
from pathlib import Path

import pandas as pd

from src.ingestion.alpaca_client import AlpacaMinuteClient
from src.ingestion.market_data import MarketDataStore
from src.ingestion.market_calendar import MarketCalendar
from src.ingestion.aggregator import FiveMinuteAggregator
from src.ingestion.daily_store import YahooDailyStore
from src.ingestion.feature_engine import (
    FeatureEngine,
    IncompleteSessionError
)


class IncrementalMarketDataIngestion:

    TIMEZONE = "America/New_York"

    DAILY_PATH = Path(
        "data/raw/intel_daily_yahoo_v5.csv"
    )

    def __init__(
        self,
        alpaca_client=None,
        minute_store=None,
        calendar=None,
        aggregator=None,
        feature_engine=None,
        daily_path=None,
        daily_store=None
    ):

        self.alpaca = (
            alpaca_client
            if alpaca_client is not None
            else AlpacaMinuteClient()
        )

        self.minute_store = (
            minute_store
            if minute_store is not None
            else MarketDataStore()
        )

        self.calendar = (
            calendar
            if calendar is not None
            else MarketCalendar()
        )

        self.aggregator = (
            aggregator
            if aggregator is not None
            else FiveMinuteAggregator(
                self.minute_store
            )
        )

        self.feature_engine = (
            feature_engine
            if feature_engine is not None
            else FeatureEngine()
        )

        self.daily_path = Path(
            daily_path
            if daily_path is not None
            else self.DAILY_PATH
        )

        if not self.daily_path.is_file():
            raise FileNotFoundError(self.daily_path)

        if self.aggregator.minute_store is not self.minute_store:
            raise ValueError(
                "Aggregator must use the same minute store"
            )

        self.daily_store = (
            daily_store
            if daily_store is not None
            else YahooDailyStore(source=self.daily_path)
        )

    # 1. Validate the processing timestamp

    @staticmethod
    def normalize_as_of(as_of=None):

        if as_of is None:

            as_of = pd.Timestamp.now(
                tz="UTC"
            ).floor("min")

        else:

            as_of = pd.Timestamp(as_of)

            if pd.isna(as_of) or as_of.tzinfo is None:

                raise ValueError(
                    "Timezone-aware as_of required"
                )

            as_of = as_of.tz_convert("UTC")

        if as_of != as_of.floor("min"):

            raise ValueError(
                "as_of must be aligned to a complete minute"
            )

        return as_of

    # 2. Identify the active trading session

    def get_active_session(self, as_of):

        local_date = as_of.tz_convert(
            self.TIMEZONE
        ).date()

        session = self.calendar.get_session(
            local_date
        )

        if session is None:
            return None

        if (
            session["market_open"] < as_of
            < session["market_close"]
        ):

            return local_date.isoformat()

        return None

    # 3. Validate completed minutes before persistence

    def validate_completed_minutes(
        self,
        regular,
        last_timestamp,
        as_of
    ):

        start = last_timestamp.tz_convert(
            self.TIMEZONE
        ).date()

        end = as_of.tz_convert(
            self.TIMEZONE
        ).date()

        schedule = self.calendar.calendar.schedule(
            start_date=start,
            end_date=end
        )

        incoming_times = pd.DatetimeIndex(
            pd.to_datetime(
                regular["timestamp"],
                utc=True
            )
        )

        sessions = []

        for date in schedule.index:

            session = date.date().isoformat()

            expected = self.calendar.expected_minutes(
                session
            )

            expected = expected[
                expected + pd.Timedelta(minutes=1)
                <= as_of
            ]

            if expected.empty:
                continue

            stored = self.minute_store.load_session(
                session
            )

            stored_times = pd.DatetimeIndex(
                pd.to_datetime(
                    stored["timestamp"],
                    utc=True
                )
            )

            available = stored_times.union(
                incoming_times[
                    incoming_times.isin(expected)
                ]
            )

            missing = expected.difference(
                available
            )

            if len(missing):

                raise IncompleteSessionError(
                    f"{session}: {len(missing)} missing minutes. "
                    f"First missing: {missing[0]}"
                )

            sessions.append(session)

        return sessions

    # 4. Execute one ingestion cycle

    def run_once(self, as_of=None):

        as_of = self.normalize_as_of(as_of)

        if as_of > pd.Timestamp.now(tz="UTC"):

            raise ValueError(
                "Future ingestion cutoff"
            )

        last_timestamp = self.minute_store.last_timestamp()

        if last_timestamp is None:

            raise RuntimeError(
                "Run historical bootstrap first"
            )

        last_timestamp = self.normalize_as_of(
            last_timestamp
        )

        if last_timestamp >= as_of:

            raise ValueError(
                "Ingestion cutoff precedes stored data"
            )

        print("\n========== INCREMENTAL INGESTION ==========")

        print("Processing cutoff:", as_of)

        print("Last stored minute:", last_timestamp)

        # 5. Download new minute candles

        raw = self.alpaca.fetch_since(
            last_timestamp,
            end=as_of,
            overlap_minutes=1
        )

        regular, removed = (
            self.calendar.filter_regular_minutes(
                raw,
                as_of=as_of
            )
        )

        # 6. Validate completeness before writing

        affected_sessions = self.validate_completed_minutes(
            regular,
            last_timestamp,
            as_of
        )

        print("Minute completeness: PASSED")

        # 7. Persist validated minutes

        if regular.empty:

            storage = {
                "inserted": 0,
                "duplicates": 0,
                "last_timestamp": last_timestamp
            }

        else:

            storage = self.minute_store.append_bars(
                regular
            )

        active_session = self.get_active_session(
            as_of
        )

        features_by_session = {}

        # 8. Aggregate and generate features

        for session in affected_sessions:

            print(f"\nProcessing session: {session}")

            five_minute = (
                self.aggregator.aggregate_session(
                    session,
                    as_of=as_of,
                    persist=True
                )
            )

            if five_minute.empty:
                continue

            # Retrieve previous daily context

            daily = self.daily_store.refresh_for_session(
                session,
                as_of=as_of
            )

            features_by_session[session] = (
                self.feature_engine.build_session(
                    five_minute,
                    daily,
                    as_of=as_of
                )
            )

        # 9. Check prediction availability

        current_features = features_by_session.get(
            active_session
        )

        model_input = None

        signal_time = None

        signal_reason = "MARKET_CLOSED"

        if active_session is not None:

            market_close = self.calendar.get_session(
                active_session
            )["market_close"]

            if current_features is None:

                signal_reason = "NO_CURRENT_SESSION_DATA"

            elif as_of.minute % 5 != 0:

                signal_reason = "NOT_5M_BOUNDARY"

            elif as_of + pd.Timedelta(minutes=60) > market_close:

                signal_reason = "INSUFFICIENT_TIME_TO_CLOSE"

            elif current_features["bar_end"].iloc[-1] != as_of:

                signal_reason = "NO_NEW_COMPLETED_5M_BAR"

            elif not bool(
                current_features["features_ready"].iloc[-1]
            ):

                signal_reason = "FEATURE_WARMUP"

            else:

                try:

                    model_input = (
                        self.feature_engine.latest_ready_window(
                            current_features,
                            window_size=16,
                            signal_time=as_of
                        )
                    )

                    signal_time = as_of.isoformat()

                    signal_reason = "READY"

                except IncompleteSessionError:

                    signal_reason = "INSUFFICIENT_READY_HISTORY"

        # 10. Final report

        result = {

            "status": (
                "PROCESSED"
                if features_by_session
                else "NO_REGULAR_SESSION_DATA"
            ),

            "ticker": "INTC",

            "as_of": as_of.isoformat(),

            "raw_candles": len(raw),

            "regular_candles": len(regular),

            "filtered_candles": removed,

            "inserted_candles": storage["inserted"],

            "duplicate_candles": storage["duplicates"],

            "last_timestamp": storage["last_timestamp"],

            "processed_sessions": sorted(
                features_by_session
            ),

            "active_session": active_session,

            "signal_time": signal_time,

            "signal_reason": signal_reason,

            "model_input": model_input,

            "model_input_shape": (
                model_input.shape
                if model_input is not None
                else None
            ),

            "current_features": current_features,

            "features_by_session": features_by_session
        }

        print("\n========== INGESTION SUMMARY ==========")

        print("Status:", result["status"])

        print("Inserted candles:", result["inserted_candles"])

        print("Duplicate candles:", result["duplicate_candles"])

        print("Processed sessions:", result["processed_sessions"])

        print("Signal:", result["signal_reason"])

        print("Model input:", result["model_input_shape"])

        return result
