
import os
import tempfile

from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from src.ingestion.market_data import DataConflictError


class MissingMinuteBarsError(ValueError):
    """A completed 5-minute candle has missing 1-minute data."""


class FiveMinuteAggregator:

    SYMBOL = "INTC"

    TIMEZONE = "America/New_York"

    COLUMNS = [
        "symbol",
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "session",
        "bar_end",
        "source_minutes"
    ]

    PRICE_COLUMNS = [
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]

    def __init__(
        self,
        minute_store,
        output_root="data/operational/v5/market_data/5m"
    ):

        self.minute_store = minute_store

        self.output_root = Path(
            output_root
        ).resolve()

        self.calendar = mcal.get_calendar(
            "NASDAQ"
        )

        self.output_root.mkdir(
            parents=True,
            exist_ok=True
        )

    # 1. Validate UTC timestamp

    @staticmethod
    def to_utc(value):

        timestamp = pd.Timestamp(value)

        if (
            pd.isna(timestamp)
            or timestamp.tzinfo is None
        ):
            raise ValueError(
                "Timezone-aware timestamp required"
            )

        return timestamp.tz_convert("UTC")

    # 2. Empty output

    @staticmethod
    def empty_frame():

        return pd.DataFrame(
            columns=FiveMinuteAggregator.COLUMNS
        )

    # 3. Retrieve official NASDAQ session

    def get_session_schedule(self, session):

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

    # 4. Output partition path

    def partition_path(self, session):

        session = pd.Timestamp(session).strftime(
            "%Y-%m-%d"
        )

        return (
            self.output_root
            / f"session={session}"
            / f"{self.SYMBOL}.csv"
        )

    # 5. Read an existing 5-minute partition

    def read_partition(self, path, session):

        frame = pd.read_csv(path)

        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"],
            utc=True
        )

        frame["bar_end"] = pd.to_datetime(
            frame["bar_end"],
            utc=True
        )

        frame["session"] = frame["session"].astype(str)

        session = pd.Timestamp(session).strftime(
            "%Y-%m-%d"
        )

        if not frame["session"].eq(session).all():

            raise ValueError(
                "Invalid 5m partition session"
            )

        if frame["timestamp"].duplicated().any():

            raise ValueError(
                "Duplicate 5m timestamps"
            )

        if not frame["timestamp"].is_monotonic_increasing:

            raise ValueError(
                "Unsorted 5m partition"
            )

        return frame[self.COLUMNS]

    # 6. Verify overlap between old and new 5m candles

    def verify_overlap(self, existing, incoming):

        old = existing.set_index("timestamp")

        new = incoming.set_index("timestamp")

        common = old.index.intersection(new.index)

        for column in self.COLUMNS:

            if column == "timestamp":
                continue

            left = old.loc[common, column]

            right = new.loc[common, column]

            if column in self.PRICE_COLUMNS:

                equal = np.isclose(
                    left.to_numpy(dtype=float),
                    right.to_numpy(dtype=float),
                    rtol=0,
                    atol=1e-9,
                    equal_nan=True
                ).all()

            else:

                equal = left.eq(right).all()

            if not equal:

                raise DataConflictError(
                    f"Conflicting 5m candle: {column}"
                )

        return len(common)

    # 7. Atomic persistence

    @staticmethod
    def atomic_write(frame, path):

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary = None

        try:

            with tempfile.NamedTemporaryFile(

                mode="w",
                encoding="utf-8",
                newline="",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False

            ) as file:

                temporary = Path(file.name)

                frame.to_csv(
                    file,
                    index=False
                )

                file.flush()

                os.fsync(file.fileno())

            os.replace(
                temporary,
                path
            )

        finally:

            if temporary is not None and temporary.exists():

                temporary.unlink()

    # 8. Persist aggregated candles without overwriting history

    def persist(self, incoming, session):

        path = self.partition_path(session)

        if path.exists():

            existing = self.read_partition(
                path,
                session
            )

            self.verify_overlap(
                existing,
                incoming
            )

            new = incoming.loc[
                ~incoming["timestamp"].isin(
                    existing["timestamp"]
                )
            ]

            if new.empty:
                return existing

            combined = pd.concat(
                [existing, new],
                ignore_index=True
            )

        else:

            combined = incoming.copy()

        combined = combined.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        if combined["timestamp"].duplicated().any():

            raise ValueError("Duplicate 5m candles")

        self.atomic_write(
            combined[self.COLUMNS],
            path
        )

        return combined

    # 9. Aggregate one trading session

    def aggregate_session(
        self,
        session,
        as_of=None,
        persist=True
    ):

        session = pd.Timestamp(session).date()

        if as_of is None:

            as_of = pd.Timestamp.now(tz="UTC")

        else:

            as_of = self.to_utc(as_of)

        market_open, market_close = (
            self.get_session_schedule(session)
        )

        minutes = self.minute_store.load_session(
            session
        )

        minutes = minutes.copy()

        minutes["timestamp"] = pd.to_datetime(
            minutes["timestamp"],
            utc=True
        )

        actual = pd.DatetimeIndex(
            minutes["timestamp"]
        )

        if actual.has_duplicates:
            raise ValueError("Duplicate 1m timestamps")

        if not actual.is_monotonic_increasing:
            raise ValueError("Unsorted 1m data")

        # Expected regular-session timestamps

        expected_1m = pd.date_range(
            start=market_open,
            end=market_close,
            freq="1min",
            inclusive="left"
        )

        unexpected = actual.difference(
            expected_1m
        )

        if len(unexpected):

            raise ValueError(
                f"Unexpected market timestamps: {list(unexpected[:5])}"
            )

        expected_5m = pd.date_range(
            start=market_open,
            end=market_close,
            freq="5min",
            inclusive="left"
        )

        # Only fully completed 5-minute candles

        completed_5m = expected_5m[

            expected_5m + pd.Timedelta(minutes=5)
            <= as_of
        ]


        if completed_5m.empty:

            return self.empty_frame()

        if minutes.empty:
            raise MissingMinuteBarsError(
                f"No minute data for {session}"
        )

        required_minutes = pd.date_range(
            start=market_open,
            end=completed_5m[-1] + pd.Timedelta(minutes=4),
            freq="1min"
        )

        # All source minutes required by the completed bars

        last_required_minute = (
            completed_5m[-1]
            + pd.Timedelta(minutes=4)
        )

        required_minutes = pd.date_range(
            start=market_open,
            end=last_required_minute,
            freq="1min"
        )

        missing = required_minutes.difference(
            actual
        )

        if len(missing):

            raise MissingMinuteBarsError(
                f"Missing completed 1m candles: {list(missing[:10])}"
            )

        # Extract only required complete minutes

        source = (
            minutes
            .set_index("timestamp")
            .loc[required_minutes]
            .reset_index()
        )

        # Group by the 5-minute opening timestamp

        source["bucket"] = (
            source["timestamp"].dt.floor("5min")
        )

        grouped = source.groupby(
            "bucket",
            sort=True
        )

        counts = grouped.size()

        if not counts.eq(5).all():

            raise MissingMinuteBarsError(
                "Incomplete 5-minute candle"
            )

        aggregated = grouped.agg({

            "symbol": "first",

            "open": "first",

            "high": "max",

            "low": "min",

            "close": "last",

            "volume": "sum"

        }).reset_index()

        aggregated = aggregated.rename(
            columns={"bucket": "timestamp"}
        )

        aggregated["session"] = session.isoformat()

        aggregated["bar_end"] = (
            aggregated["timestamp"]
            + pd.Timedelta(minutes=5)
        )

        aggregated["source_minutes"] = (
            counts.to_numpy()
        )

        aggregated = aggregated[self.COLUMNS]

        # Verify expected output timestamps

        if not pd.DatetimeIndex(
            aggregated["timestamp"]
        ).equals(completed_5m):

            raise ValueError(
                "Unexpected 5m aggregation timestamps"
            )

        assert aggregated["source_minutes"].eq(5).all()

        assert (
            aggregated["bar_end"] <= as_of
        ).all()

        assert (
            aggregated["bar_end"] <= market_close
        ).all()

        if not np.isfinite(
            aggregated[self.PRICE_COLUMNS].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                "Non-finite aggregated candles"
            )

        if persist:

            self.persist(
                aggregated,
                session
            )

        return aggregated
