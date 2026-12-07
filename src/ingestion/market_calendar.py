
import pandas as pd
import pandas_market_calendars as mcal


class MarketCalendar:

    TIMEZONE = "America/New_York"

    def __init__(self):

        self.calendar = mcal.get_calendar("NASDAQ")

    # 1. Retrieve official session boundaries

    def get_session(self, session):

        session = pd.Timestamp(session).date()

        schedule = self.calendar.schedule(
            start_date=session,
            end_date=session
        )

        if schedule.empty:
            return None

        row = schedule.iloc[0]

        return {
            "session": session,
            "market_open": row["market_open"],
            "market_close": row["market_close"]
        }

    # 2. Expected regular 1-minute timestamps

    def expected_minutes(self, session):

        info = self.get_session(session)

        if info is None:
            return pd.DatetimeIndex(
                [],
                tz="UTC"
            )

        return pd.date_range(
            start=info["market_open"],
            end=info["market_close"],
            freq="1min",
            inclusive="left"
        )

    # 3. Filter regular trading hours

    def filter_regular_minutes(
        self,
        bars,
        as_of=None
    ):

        if bars.empty:
            return bars.copy(), 0

        if "timestamp" not in bars.columns:
            raise ValueError("Missing timestamp")

        frame = bars.copy()

        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"],
            utc=True
        )

        if frame["timestamp"].duplicated().any():
            raise ValueError("Duplicate timestamps")

        if not frame["timestamp"].is_monotonic_increasing:
            raise ValueError("Unsorted timestamps")

        if as_of is None:

            as_of = pd.Timestamp.now(tz="UTC")

        else:

            as_of = pd.Timestamp(as_of)

            if as_of.tzinfo is None:
                raise ValueError("Timezone-aware as_of required")

            as_of = as_of.tz_convert("UTC")

        local_sessions = (
            frame["timestamp"]
            .dt.tz_convert(self.TIMEZONE)
            .dt.strftime("%Y-%m-%d")
        )

        keep = pd.Series(
            False,
            index=frame.index
        )

        # Process each session independently

        for session in local_sessions.unique():

            expected = self.expected_minutes(session)

            # A 1m candle must be completely closed

            expected = expected[
                expected + pd.Timedelta(minutes=1)
                <= as_of
            ]

            mask = local_sessions.eq(session)

            keep.loc[mask] = (
                frame.loc[mask, "timestamp"]
                .isin(expected)
            )

        filtered = frame.loc[keep].copy()

        filtered = filtered.reset_index(drop=True)

        removed = len(frame) - len(filtered)

        return filtered, removed

    # 4. Check whether a 1m timestamp belongs to RTH

    def is_regular_minute(self, timestamp):

        timestamp = pd.Timestamp(timestamp)

        if timestamp.tzinfo is None:
            raise ValueError("Timezone-aware timestamp required")

        timestamp = timestamp.tz_convert("UTC")

        session = timestamp.tz_convert(
            self.TIMEZONE
        ).date()

        expected = self.expected_minutes(session)

        return timestamp in expected
