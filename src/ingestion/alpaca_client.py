
import os

import numpy as np
import pandas as pd

from dotenv import load_dotenv

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed, Adjustment


class AlpacaMinuteClient:

    SYMBOL = "INTC"

    CHUNK_DAYS = 7

    OVERLAP_MINUTES = 1

    COLUMNS = [
        "symbol",
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "trade_count",
        "vwap"
    ]

    REQUIRED_COLUMNS = [
        "symbol",
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]

    def __init__(self, symbol=SYMBOL, client=None):

        self.symbol = symbol.upper()

        # Load credentials from .env

        load_dotenv()

        # Allow dependency injection for testing

        self.client = client or self.create_client()

    # 1. Initialize Alpaca client

    @staticmethod
    def create_client():

        api_key = os.getenv("ALPACA_API_KEY")

        secret_key = os.getenv("ALPACA_SECRET_KEY")

        if not api_key or not secret_key:

            raise ValueError(
                "Missing Alpaca API credentials"
            )

        return StockHistoricalDataClient(
            api_key=api_key,
            secret_key=secret_key
        )

    # 2. Validate timestamps

    @staticmethod
    def to_utc(value):

        timestamp = pd.Timestamp(value)

        if (
            pd.isna(timestamp)
            or timestamp.tzinfo is None
            or timestamp.utcoffset() is None
        ):
            raise ValueError(
                "Timezone-aware timestamp required"
            )

        return timestamp.tz_convert("UTC")

    # 3. Empty result with a stable schema

    def empty_frame(self):

        return pd.DataFrame(
            columns=self.COLUMNS
        )

    # 4. Normalize Alpaca response

    def normalize_bars(self, response):

        if hasattr(response, "df"):

            frame = response.df.copy()

        else:

            frame = response.copy()

        if frame.empty:
            return self.empty_frame()

        # Alpaca can return a MultiIndex:
        # symbol + timestamp

        if isinstance(frame.index, pd.MultiIndex):

            frame = frame.reset_index()

        elif (
            "timestamp" not in frame.columns
            and isinstance(frame.index, pd.DatetimeIndex)
        ):

            frame = frame.reset_index()

        frame.columns = [
            str(column).lower().strip()
            for column in frame.columns
        ]

        if (
            "datetime" in frame.columns
            and "timestamp" not in frame.columns
        ):

            frame = frame.rename(
                columns={"datetime": "timestamp"}
            )

        # Single-symbol requests may have no symbol column

        if "symbol" not in frame.columns:

            frame["symbol"] = self.symbol

        missing = (
            set(self.REQUIRED_COLUMNS)
            - set(frame.columns)
        )

        if missing:

            raise ValueError(
                f"Missing Alpaca columns: {missing}"
            )

        frame["symbol"] = (
            frame["symbol"].astype(str).str.upper()
        )

        if not frame["symbol"].eq(self.symbol).all():

            raise ValueError("Unexpected symbol")

        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"],
            utc=True,
            errors="raise"
        )

        numeric_columns = [
            "open",
            "high",
            "low",
            "close",
            "volume"
        ]

        for column in numeric_columns:

            frame[column] = pd.to_numeric(
                frame[column],
                errors="raise"
            )

        if not np.isfinite(
            frame[numeric_columns].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                "Non-finite market data"
            )

        if not (
            frame[
                ["open", "high", "low", "close"]
            ] > 0
        ).all().all():

            raise ValueError("Non-positive prices")

        if (frame["volume"] < 0).any():

            raise ValueError("Negative volume")

        if (
            frame["high"]
            < frame[["open", "close", "low"]].max(axis=1)
        ).any():

            raise ValueError("Invalid high prices")

        if (
            frame["low"]
            > frame[["open", "close", "high"]].min(axis=1)
        ).any():

            raise ValueError("Invalid low prices")

        # Optional Alpaca fields

        for column in ["trade_count", "vwap"]:

            if column not in frame.columns:

                frame[column] = np.nan

        # Keep a stable schema

        frame = frame[self.COLUMNS]

        frame = frame.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        if frame["timestamp"].duplicated().any():

            raise ValueError(
                "Duplicate Alpaca timestamps"
            )

        if not (
            frame["timestamp"].dt.second.eq(0)
            & frame["timestamp"].dt.microsecond.eq(0)
        ).all():

            raise ValueError(
                "Unexpected minute timestamp alignment"
            )

        return frame

    # 5. Download one bounded time interval

    def download_chunk(self, start, end):

        request = StockBarsRequest(

            symbol_or_symbols=self.symbol,

            timeframe=TimeFrame.Minute,

            start=start.to_pydatetime(),

            end=end.to_pydatetime(),

            limit=10000,

            feed=DataFeed.SIP,

            adjustment=Adjustment.RAW
        )

        response = self.client.get_stock_bars(
            request
        )

        return self.normalize_bars(response)

    # 6. Download a historical or incremental range

    def fetch_range(self, start, end=None):

        start = self.to_utc(start).floor("min")

        # End is an exclusive completion boundary

        if end is None:

            boundary = pd.Timestamp.now(
                tz="UTC"
            ).floor("min")

        else:

            boundary = self.to_utc(end).floor("min")

        if start >= boundary:

            return self.empty_frame()

        frames = []

        cursor = start

        while cursor < boundary:

            chunk_end = min(

                cursor + pd.Timedelta(
                    days=self.CHUNK_DAYS
                ),

                boundary
            )

            frame = self.download_chunk(
                cursor,
                chunk_end
            )

            if not frame.empty:

                timestamps = frame["timestamp"]

                # Keep only bars belonging to this chunk

                mask = (
                    (timestamps >= cursor)
                    & (timestamps < chunk_end)
                )

                # A 1-minute candle is usable only
                # after its complete minute has elapsed

                mask &= (
                    timestamps
                    + pd.Timedelta(minutes=1)
                    <= chunk_end
                )

                mask &= (
                    timestamps
                    + pd.Timedelta(minutes=1)
                    <= boundary
                )

                frame = frame.loc[mask]

                if not frame.empty:

                    frames.append(frame)

            print(
                f"Fetched: {cursor} -> {chunk_end} | "
                f"{len(frame)} complete candles",
                flush=True
            )

            cursor = chunk_end

        if not frames:

            return self.empty_frame()

        result = pd.concat(
            frames,
            ignore_index=True
        )

        result = result.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        if result["timestamp"].duplicated().any():

            raise ValueError(
                "Duplicate timestamps across download chunks"
            )

        return result

    # 7. Incremental download with one-bar overlap

    def fetch_since(
        self,
        last_timestamp,
        end=None,
        overlap_minutes=OVERLAP_MINUTES
    ):

        if (
            isinstance(overlap_minutes, bool)
            or not isinstance(overlap_minutes, int)
            or overlap_minutes < 0
        ):

            raise ValueError("Invalid overlap")

        last_timestamp = self.to_utc(
            last_timestamp
        ).floor("min")

        # Re-fetch the last stored minute to detect
        # missing or corrected market data later

        start = (
            last_timestamp
            - pd.Timedelta(minutes=overlap_minutes)
        )

        return self.fetch_range(
            start=start,
            end=end
        )
