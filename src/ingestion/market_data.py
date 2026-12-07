
import os
import tempfile

from pathlib import Path

import numpy as np
import pandas as pd


class DataConflictError(ValueError):
    """An existing candle differs from a newly received candle."""


class MarketDataStore:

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
        "trade_count",
        "vwap"
    ]

    PRICE_COLUMNS = [
        "open",
        "high",
        "low",
        "close"
    ]

    NUMERIC_COLUMNS = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "trade_count",
        "vwap"
    ]

    def __init__(
        self,
        root="data/operational/v5/market_data/1m",
        symbol=SYMBOL
    ):

        self.symbol = symbol.upper()

        self.root = Path(root).resolve()

        # Protect historical research and V4/V5 results

        protected = [
            Path("data/raw").resolve(),
            Path("data/processed").resolve(),
            Path(
                "results/experiments/"
                "tcn_v4_full_validation_blockchain"
            ).resolve(),
            Path("results/experiments/v5").resolve()
        ]

        for path in protected:

            if self.root == path or path in self.root.parents:

                raise ValueError(
                    f"Protected directory cannot be used: {path}"
                )

        self.root.mkdir(
            parents=True,
            exist_ok=True
        )

    # 1. Normalize and validate incoming candles

    def normalize(self, frame):

        if frame.empty:

            return pd.DataFrame(
                columns=self.COLUMNS
            )

        frame = frame.copy()

        frame.columns = (
            frame.columns.str.lower().str.strip()
        )

        if "datetime" in frame.columns and "timestamp" not in frame.columns:

            frame = frame.rename(
                columns={"datetime": "timestamp"}
            )

        if "symbol" not in frame.columns:
            raise ValueError("Missing symbol")

        required = {
            "symbol",
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume"
        }

        missing = required - set(frame.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        for column in ["trade_count", "vwap"]:

            if column not in frame.columns:
                frame[column] = np.nan

        frame = frame[self.COLUMNS]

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

        for column in self.NUMERIC_COLUMNS:

            frame[column] = pd.to_numeric(
                frame[column],
                errors="raise"
            )

        required_numeric = [
            "open", "high", "low", "close", "volume"
        ]

        if not np.isfinite(
            frame[required_numeric].to_numpy(dtype=float)
        ).all():

            raise ValueError("Non-finite required values")

        for column in ["trade_count", "vwap"]:

            values = frame[column].dropna().to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(f"Invalid {column}")

        if (
            frame[["open", "high", "low", "close"]]
            <= 0
        ).any().any():

            raise ValueError("Non-positive prices")

        if (frame["volume"] < 0).any():
            raise ValueError("Negative volume")

        if (
            frame["high"]
            < frame[["open", "close", "low"]].max(axis=1)
        ).any():

            raise ValueError("Invalid high")

        if (
            frame["low"]
            > frame[["open", "close", "high"]].min(axis=1)
        ).any():

            raise ValueError("Invalid low")

        if (
            frame["trade_count"].dropna() < 0
        ).any():

            raise ValueError("Negative trade count")

        if (
            frame["vwap"].dropna() <= 0
        ).any():

            raise ValueError("Invalid VWAP")

        if (
            frame["timestamp"].dt.second.ne(0).any()
            or frame["timestamp"].dt.microsecond.ne(0).any()
        ):

            raise ValueError("Invalid minute alignment")

        frame = frame.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        if frame["timestamp"].duplicated().any():

            raise ValueError("Duplicate incoming timestamps")

        return frame

    # 2. Convert UTC timestamps to New York sessions

    def session_dates(self, frame):

        return (
            frame["timestamp"]
            .dt.tz_convert(self.TIMEZONE)
            .dt.strftime("%Y-%m-%d")
        )

    # 3. Generate a partition path

    def partition_path(self, session):

        return (
            self.root
            / f"session={session}"
            / f"{self.symbol}.csv"
        )

    # 4. Read and validate an existing partition

    def read_partition(self, path, session):

        frame = pd.read_csv(path)

        frame = self.normalize(frame)

        actual_sessions = self.session_dates(frame)

        if not actual_sessions.eq(session).all():

            raise ValueError(
                "Partition contains another trading session"
            )

        return frame

    # 5. Compare overlapping candles


    def verify_overlap(self, existing, incoming):

        old = existing.set_index("timestamp")

        new = incoming.set_index("timestamp")

        # Timestamp is already the index
        common = old.index.intersection(new.index)

        for column in self.COLUMNS:

            if column == "timestamp":
                continue

            left = old.loc[common, column]

            right = new.loc[common, column]

            if column == "symbol":

                equal = left.eq(right).all()

            else:

                equal = np.isclose(
                    left.to_numpy(dtype=float),
                    right.to_numpy(dtype=float),
                    rtol=0,
                    atol=1e-9,
                    equal_nan=True
                ).all()

            if not equal:

                raise DataConflictError(
                    f"Existing candle differs: "
                    f"{column}, timestamps={list(common)}"
                )

        return len(common)


    # 6. Atomic CSV write

    @staticmethod
    def atomic_write(frame, path):

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_path = None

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

                temporary_path = Path(file.name)

                frame.to_csv(
                    file,
                    index=False
                )

                file.flush()

                os.fsync(file.fileno())

            # Atomic replacement within the same filesystem

            os.replace(
                temporary_path,
                path
            )

        finally:

            if (
                temporary_path is not None
                and temporary_path.exists()
            ):

                temporary_path.unlink()

    # 7. Incremental storage

    def append_bars(self, incoming):

        incoming = self.normalize(incoming)

        if incoming.empty:

            return {
                "inserted": 0,
                "duplicates": 0,
                "sessions_updated": 0,
                "last_timestamp": self.last_timestamp()
            }

        incoming = incoming.copy()

        incoming["_session"] = self.session_dates(
            incoming
        )

        plans = []

        inserted = 0
        duplicates = 0

        # Preflight every partition before writing anything

        for session, group in incoming.groupby(
            "_session",
            sort=True
        ):

            group = group.drop(
                columns="_session"
            ).reset_index(drop=True)

            path = self.partition_path(session)

            if path.exists():

                existing = self.read_partition(
                    path,
                    session
                )

            else:

                existing = pd.DataFrame(
                    columns=self.COLUMNS
                )

            overlap = self.verify_overlap(
                existing,
                group
            )

            duplicates += overlap

            new_rows = group.loc[
                ~group["timestamp"].isin(
                    existing["timestamp"]
                )
            ]

            if new_rows.empty:
                continue

            combined = pd.concat(
                [existing, new_rows],
                ignore_index=True
            )

            combined = combined.sort_values(
                "timestamp"
            ).reset_index(drop=True)

            if combined["timestamp"].duplicated().any():

                raise ValueError(
                    "Duplicate timestamps after merge"
                )

            plans.append((combined, path))

            inserted += len(new_rows)

        # Write only after all overlap checks have passed

        for combined, path in plans:

            self.atomic_write(
                combined,
                path
            )

        return {

            "inserted": inserted,

            "duplicates": duplicates,

            "sessions_updated": len(plans),

            "last_timestamp": self.last_timestamp()
        }

    # 8. Get the latest stored timestamp

    def last_timestamp(self):

        partitions = sorted(
            self.root.glob(
                f"session=*/{self.symbol}.csv"
            )
        )

        if not partitions:
            return None

        latest = pd.read_csv(
            partitions[-1],
            usecols=["timestamp"]
        )

        latest["timestamp"] = pd.to_datetime(
            latest["timestamp"],
            utc=True
        )

        return latest["timestamp"].max()

    # 9. Read one trading session

    def load_session(self, session):

        session = pd.Timestamp(session).strftime(
            "%Y-%m-%d"
        )

        path = self.partition_path(session)

        if not path.exists():

            return pd.DataFrame(
                columns=self.COLUMNS
            )

        return self.read_partition(
            path,
            session
        )

    # 10. Bootstrap from an existing historical CSV

    def bootstrap_csv(
        self,
        source,
        chunksize=25000
    ):

        source = Path(source).resolve()

        if not source.is_file():
            raise FileNotFoundError(source)

        if list(
            self.root.glob("session=*/INTC.csv")
        ):

            raise FileExistsError(
                "Operational store is not empty"
            )

        total_inserted = 0
        total_duplicates = 0

        for chunk in pd.read_csv(
            source,
            chunksize=chunksize
        ):

            result = self.append_bars(chunk)

            total_inserted += result["inserted"]

            total_duplicates += result["duplicates"]

            print(
                "Imported:",
                total_inserted,
                "candles",
                flush=True
            )

        return {

            "inserted": total_inserted,

            "duplicates": total_duplicates,

            "last_timestamp": self.last_timestamp()
        }
