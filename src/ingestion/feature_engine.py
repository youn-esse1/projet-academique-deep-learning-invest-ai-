
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from src.ingestion.daily_context import DailyContextEngine

# Reuse the exact historical V5 feature implementation
from src.ingestion.intraday_features_v5 import (
    build_session_features as build_reference_session_features,
    FEATURES,
    INTRADAY_FEATURES,
    DAILY_FEATURES
)


class IncompleteSessionError(ValueError):
    """The 5-minute session data is incomplete."""


class FeatureEngine:

    TIMEZONE = "America/New_York"

    FREQUENCY = "5min"

    def __init__(self):

        self.daily_engine = DailyContextEngine()

        self.calendar = mcal.get_calendar(
            "NASDAQ"
        )

        self.feature_names = FEATURES.copy()

        assert len(INTRADAY_FEATURES) == 12

        assert len(DAILY_FEATURES) == 7

        assert len(self.feature_names) == 19

    # 1. Get official NASDAQ session boundaries

    def get_session_bounds(self, session):

        session = pd.Timestamp(session).date()

        schedule = self.calendar.schedule(
            start_date=session,
            end_date=session
        )

        if schedule.empty:

            raise ValueError(
                f"No NASDAQ session: {session}"
            )

        row = schedule.iloc[0]

        return (
            row["market_open"],
            row["market_close"]
        )

    # 2. Normalize 5-minute candles

    def normalize_intraday(self, bars):

        if bars.empty:

            raise ValueError("Empty intraday dataset")

        bars = bars.copy()

        bars["timestamp"] = pd.to_datetime(
            bars["timestamp"],
            utc=True
        )

        bars = bars.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        if bars["timestamp"].duplicated().any():

            raise ValueError("Duplicate 5m timestamps")

        required = [
            "open",
            "high",
            "low",
            "close",
            "volume"
        ]

        if not np.isfinite(
            bars[required].to_numpy(dtype=float)
        ).all():

            raise ValueError("Invalid OHLCV values")

        if "source_minutes" in bars.columns:

            if not bars["source_minutes"].eq(5).all():

                raise IncompleteSessionError(
                    "5m candle does not contain five source minutes"
                )

        if "bar_end" in bars.columns:

            expected_end = (
                bars["timestamp"]
                + pd.Timedelta(minutes=5)
            )

            actual_end = pd.to_datetime(
                bars["bar_end"],
                utc=True
            )

            if not actual_end.equals(expected_end):

                raise ValueError("Invalid bar_end")

        return bars

    # 3. Validate a single session and remove incomplete bars

    def prepare_session_bars(
        self,
        bars,
        as_of
    ):

        bars = self.normalize_intraday(bars)

        as_of = pd.Timestamp(as_of)

        if as_of.tzinfo is None:

            raise ValueError(
                "Timezone-aware as_of required"
            )

        as_of = as_of.tz_convert("UTC")

        sessions = (
            bars["timestamp"]
            .dt.tz_convert(self.TIMEZONE)
            .dt.tz_localize(None)
            .dt.normalize()
        )

        if sessions.nunique() != 1:

            raise ValueError(
                "Expected exactly one trading session"
            )

        session = sessions.iloc[0]

        market_open, market_close = (
            self.get_session_bounds(session)
        )

        # Remove all bars not yet fully completed

        bars["bar_end"] = (
            bars["timestamp"]
            + pd.Timedelta(minutes=5)
        )

        bars = bars.loc[
            bars["bar_end"] <= as_of
        ].copy()

        if bars.empty:

            raise IncompleteSessionError(
                "No completed 5m candles"
            )

        # All completed 5m timestamps expected so far

        expected = pd.date_range(
            start=market_open,
            end=market_close,
            freq=self.FREQUENCY,
            inclusive="left"
        )

        expected_completed = expected[
            expected + pd.Timedelta(minutes=5)
            <= as_of
        ]

        actual = pd.DatetimeIndex(
            bars["timestamp"]
        )

        if not actual.equals(expected_completed):

            missing = expected_completed.difference(actual)

            unexpected = actual.difference(expected_completed)

            raise IncompleteSessionError({

                "missing": list(missing[:10]),

                "unexpected": list(unexpected[:10])

            })

        return bars, session, market_open, market_close

    # 4. Build intraday features using the original V5 formulas

    def compute_intraday_features(
        self,
        context,
        market_open,
        market_close
    ):

        result = build_reference_session_features(
            context,
            market_open,
            market_close
        )

        expected_ready = np.isfinite(
            result[self.feature_names].to_numpy(
                dtype=float
            )
        ).all(axis=1)

        actual_ready = result[
            "features_ready"
        ].to_numpy(dtype=bool)

        if not np.array_equal(
            actual_ready,
            expected_ready
        ):
            raise ValueError(
                "Feature readiness mismatch"
            )


        if not result["session_progress"].between(0, 1).all():

            raise ValueError("Invalid session progress")

        if not result["close_location"].between(0, 1).all():

            raise ValueError("Invalid close location")

        if not (
            result["daily_source_date"] < result["session"]
        ).all():

            raise ValueError("Daily lookahead detected")

        return result

    # 5. Build features for the current live session

    def build_session(
        self,
        bars,
        daily,
        as_of
    ):

        bars, session, market_open, market_close = (
            self.prepare_session_bars(
                bars,
                as_of
            )
        )

        # Attach the previous completed daily context

        context = self.daily_engine.attach_daily_context(
            bars,
            daily
        )

        features = self.compute_intraday_features(
            context,
            market_open,
            market_close
        )

        if not features["timestamp"].is_monotonic_increasing:

            raise ValueError("Unsorted feature output")

        print("\n========== LIVE FEATURE ENGINE ==========")

        print("Session:", session.date())

        print("Completed 5m candles:", len(features))

        print("Intraday features:", len(INTRADAY_FEATURES))

        print("Daily features:", len(DAILY_FEATURES))

        print("Total features:", len(self.feature_names))

        print(
            "Ready candles:",
            int(features["features_ready"].sum())
        )

        return features

    # 6. Build features for the complete historical dataset

    def build_history(
        self,
        intraday,
        daily
    ):

        # Compute daily context once for all sessions

        context = self.daily_engine.attach_daily_context(
            intraday,
            daily
        )

        start = context["session"].min()

        end = context["session"].max()

        schedule = self.calendar.schedule(
            start_date=start,
            end_date=end
        )

        frames = []

        for session, group in context.groupby(
            "session",
            sort=True
        ):

            market_open = schedule.loc[
                session,
                "market_open"
            ]

            market_close = schedule.loc[
                session,
                "market_close"
            ]

            expected = pd.date_range(
                start=market_open,
                end=market_close,
                freq=self.FREQUENCY,
                inclusive="left"
            )

            actual = pd.DatetimeIndex(
                group["timestamp"]
            )

            if not actual.equals(expected):

                raise IncompleteSessionError(
                    f"Incomplete historical session: {session}"
                )

            features = self.compute_intraday_features(
                group,
                market_open,
                market_close
            )

            frames.append(features)

        result = pd.concat(
            frames,
            ignore_index=True
        )

        result = result.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        if result["timestamp"].duplicated().any():

            raise ValueError("Duplicate feature timestamps")

        return result

    # 7. Get the latest valid model input window

    def latest_ready_window(
        self,
        features,
        window_size=16,
        signal_time=None
    ):

        current = features.copy()

        if signal_time is not None:

            signal = pd.Timestamp(signal_time)

            if signal.tzinfo is None:

                raise ValueError(
                    "Timezone-aware signal required"
                )

            signal = signal.tz_convert("UTC")

            current = current.loc[
                pd.to_datetime(
                    current["bar_end"],
                    utc=True
                ) <= signal
            ]

        ready = current.loc[
            current["features_ready"]
        ]

        window = ready.tail(
            window_size
        ).copy()

        if len(window) != window_size:

            raise IncompleteSessionError(
                "Insufficient ready feature history"
            )

        timestamps = pd.DatetimeIndex(
            pd.to_datetime(
                window["bar_end"],
                utc=True
            )
        )

        expected = pd.date_range(
            end=timestamps[-1],
            periods=window_size,
            freq=self.FREQUENCY
        )

        if not timestamps.equals(expected):

            raise IncompleteSessionError(
                "Non-contiguous model input window"
            )

        X = window[
            self.feature_names
        ].to_numpy(dtype=np.float32)

        if not np.isfinite(X).all():

            raise ValueError(
                "Invalid model input"
            )

        return X
