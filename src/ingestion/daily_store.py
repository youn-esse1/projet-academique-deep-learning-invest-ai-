
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import yfinance as yf

from src.ingestion.market_data import MarketDataStore


class YahooDailyStore:

    SYMBOL = "INTC"
    TIMEZONE = "America/New_York"

    COLUMNS = [
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
        "dividends",
        "stock_splits"
    ]

    def __init__(
        self,
        source="data/raw/intel_daily_yahoo_v5.csv",
        path="data/operational/v5/daily/INTC.csv",
        fetch=None
    ):

        self.source = Path(source).resolve()
        self.path = Path(path).resolve()

        self.calendar = mcal.get_calendar("NASDAQ")

        # Allow a fake downloader during testing
        self.fetch = fetch if fetch is not None else self.download

        protected = [
            Path("data/raw").resolve(),
            Path("data/processed").resolve(),
            Path("results/experiments").resolve()
        ]

        if self.path == self.source:
            raise ValueError("Historical source is protected")

        for directory in protected:

            if self.path == directory or directory in self.path.parents:
                raise ValueError("Protected output location")

    # 1. Normalize and validate daily data

    def normalize(self, frame):

        if frame.empty:
            raise ValueError("Empty daily dataset")

        frame = frame.copy()

        if isinstance(frame.index, pd.DatetimeIndex):
            frame = frame.rename_axis("date").reset_index()

        frame.columns = (
            frame.columns.str.lower()
            .str.strip()
            .str.replace(" ", "_")
        )

        if "date" not in frame.columns:
            raise ValueError("Missing daily date")

        dates = pd.DatetimeIndex(
            pd.to_datetime(frame["date"], errors="raise")
        )

        if dates.tz is not None:

            dates = (
                dates.tz_convert(self.TIMEZONE)
                .tz_localize(None)
            )

        frame["date"] = dates.normalize().astype("datetime64[ns]")

        if frame["date"].isna().any():
            raise ValueError("Invalid daily date")

        missing = set(self.COLUMNS) - set(frame.columns)

        if missing:
            raise ValueError(f"Missing daily columns: {missing}")

        for column in self.COLUMNS:

            frame[column] = pd.to_numeric(
                frame[column],
                errors="raise"
            )

        frame = (
            frame[["date", *self.COLUMNS]]
            .set_index("date")
            .sort_index()
        )

        if frame.index.has_duplicates:
            raise ValueError("Duplicate daily dates")

        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError("Non-finite daily values")

        if (frame[["open", "high", "low", "close", "adj_close"]] <= 0).any().any():
            raise ValueError("Invalid prices")

        if (frame["volume"] < 0).any():
            raise ValueError("Negative volume")

        if (frame["high"] < frame[["open", "close", "low"]].max(axis=1)).any():
            raise ValueError("Invalid high")

        if (frame["low"] > frame[["open", "close", "high"]].min(axis=1)).any():
            raise ValueError("Invalid low")

        return frame

    # 2. Load existing history

    def load(self):

        path = self.path if self.path.exists() else self.source

        return self.normalize(
            pd.read_csv(path)
        )

    # 3. Download only the requested daily range

    def download(self, start, end):

        ticker = yf.Ticker(self.SYMBOL)

        return ticker.history(
            start=start,
            end=end,
            interval="1d",
            auto_adjust=False,
            actions=True
        )

    # 4. Find the previous completed trading session

    def previous_session(self, session, as_of=None):

        session = pd.Timestamp(session).normalize()

        if as_of is None:
            as_of = pd.Timestamp.now(tz="UTC")

        else:
            as_of = pd.Timestamp(as_of)

        if pd.isna(as_of) or as_of.tzinfo is None:
            raise ValueError("Timezone-aware as_of required")

        as_of = as_of.tz_convert("UTC")

        schedule = self.calendar.schedule(
            start_date=session - pd.Timedelta(days=30),
            end_date=session
        )

        if len(schedule) < 2 or schedule.index[-1] != session:
            raise ValueError("Invalid NASDAQ trading session")

        previous = schedule.index[-2]

        previous_close = schedule.iloc[-2]["market_close"]

        if as_of < previous_close:
            raise ValueError("Previous session is not completed")

        return previous

    # 5. Compare overlapping provider data

    def verify_overlap(self, existing, incoming):

        common = existing.index.intersection(incoming.index)

        if common.empty:
            raise ValueError("Missing daily overlap")

        # Keep strict validation for prices and corporate actions.

        columns = [
            column for column in self.COLUMNS
            if column not in ("adj_close", "volume")
        ]

        if not np.allclose(
            existing.loc[common, columns].to_numpy(dtype=float),
            incoming.loc[common, columns].to_numpy(dtype=float),
            rtol=0,
            atol=1e-6
        ):
            raise ValueError(
                "Yahoo price or corporate action revision detected"
            )

        # Accept minor volume revisions only.
        # Previously stored values remain unchanged.

        old_volume = existing.loc[
            common, "volume"
        ].to_numpy(dtype=float)

        new_volume = incoming.loc[
            common, "volume"
        ].to_numpy(dtype=float)

        if (
            not np.isfinite(old_volume).all()
            or not np.isfinite(new_volume).all()
            or (old_volume < 0).any()
            or (new_volume < 0).any()
        ):
            raise ValueError("Invalid daily volume")

        relative = (
            np.abs(new_volume - old_volume)
            / np.maximum(np.abs(old_volume), 1.0)
        )

        if (relative > 0.01).any():
            raise ValueError(
                "Yahoo volume revision exceeds 1%: "
                f"{relative.max() * 100:.6f}%"
            )

        for date, before, after, delta in zip(
            common, old_volume, new_volume, relative
        ):
            if before != after:
                print(
                    "DAILY VOLUME REVISION ACCEPTED:",
                    str(date),
                    "| Stored:", before,
                    "| Yahoo:", after,
                    "| Difference:", f"{delta * 100:.6f}%",
                    "| Historical value preserved"
                )

    # 6. Incremental daily update

    def refresh_for_session(self, session, as_of=None):

        required_date = self.previous_session(
            session,
            as_of
        )

        existing = self.load()

        last_date = existing.index.max()

        print("Last stored daily candle:", last_date.date())
        print("Required daily context:", required_date.date())

        inserted = 0

        if last_date < required_date:

            # Include the last existing day to verify overlap.

            start = last_date.strftime("%Y-%m-%d")

            end = (
                required_date + pd.Timedelta(days=1)
            ).strftime("%Y-%m-%d")

            incoming = self.normalize(
                self.fetch(start, end)
            )

            expected = self.calendar.schedule(
                start_date=last_date,
                end_date=required_date
            ).index

            missing = expected.difference(incoming.index)

            unexpected = incoming.index.difference(expected)

            if len(missing) or len(unexpected):

                raise ValueError(
                    f"Daily calendar mismatch: "
                    f"missing={list(missing)}, "
                    f"unexpected={list(unexpected)}"
                )

            self.verify_overlap(
                existing,
                incoming
            )

            new = incoming.loc[
                incoming.index > last_date
            ]

            # A new split may change the historical price basis.
            # Stop rather than silently mixing incompatible data.

            if new["stock_splits"].ne(0).any():
                raise ValueError("New stock split requires an audit")

            existing = pd.concat(
                [existing, new]
            ).sort_index()

            inserted = len(new)

        # Return only data available for the requested session.

        history = existing.loc[:required_date].copy()

        if history.empty or history.index.max() != required_date:
            raise ValueError("Required daily context is unavailable")

        # Initialize or update only the operational file.

        if inserted > 0 or not self.path.exists():

            MarketDataStore.atomic_write(
                existing.reset_index(),
                self.path
            )

        print("New daily candles:", inserted)
        print("Daily context ready:", required_date.date())

        return history.reset_index()
