
import hashlib
import sqlite3

from pathlib import Path
from datetime import date, datetime, timezone
from contextlib import contextmanager

import pandas as pd

from src.ingestion.market_calendar import MarketCalendar
from src.blockchain.ledger import HashLedger


class SimulationStateError(ValueError):
    pass


class OfficialSimulationState:

    INITIAL_CASH = 1_000_000

    MODEL_RUN_ID = "20261127T040641047972Z"

    POLICY = "CASH"

    TICKER = "INTC"

    def __init__(
        self,
        path="results/operational/v5/official/state.sqlite3",
        start_session="2026-11-27",
        end_session="2026-12-04",
        model_run_id=MODEL_RUN_ID
    ):

        self.path = Path(path).resolve()

        self.start_session = date.fromisoformat(
            start_session
        ).isoformat()

        self.end_session = date.fromisoformat(
            end_session
        ).isoformat()

        self.model_run_id = model_run_id

        self.calendar = MarketCalendar()

        self.ledger_root = (
            self.path.parent / "ledgers"
        ).resolve()

        # Protect historical experiments

        protected = [
            Path("data/raw").resolve(),
            Path("data/processed").resolve(),
            Path("results/experiments").resolve()
        ]

        for directory in protected:

            if (
                self.path == directory
                or directory in self.path.parents
            ):

                raise SimulationStateError(
                    "Protected historical location"
                )

        schedule = self.calendar.calendar.schedule(
            start_date=self.start_session,
            end_date=self.end_session
        )

        self.sessions = [
            session.date().isoformat()
            for session in schedule.index
        ]

        if not self.sessions:

            raise SimulationStateError(
                "Empty simulation period"
            )

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.ledger_root.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize()

        # Verify existing committed sessions on restart

        self.audit()

    # 1. Database connection

    @contextmanager
    def connect(self):

        connection = sqlite3.connect(
            self.path,
            timeout=30
        )

        connection.row_factory = sqlite3.Row

        try:

            with connection:

                yield connection

        finally:

            connection.close()

    # 2. Initialize database

    def initialize(self):

        with self.connect() as db:

            db.execute("BEGIN IMMEDIATE")

            db.execute("""
                CREATE TABLE IF NOT EXISTS simulation_config (

                    id INTEGER PRIMARY KEY CHECK (id = 1),

                    ticker TEXT NOT NULL,

                    model_run_id TEXT NOT NULL,

                    policy TEXT NOT NULL,

                    initial_cash INTEGER NOT NULL,

                    start_session TEXT NOT NULL,

                    end_session TEXT NOT NULL

                )
            """)

            db.execute("""
                CREATE TABLE IF NOT EXISTS session_commits (

                    session TEXT PRIMARY KEY,

                    cash REAL NOT NULL
                        CHECK (cash = 1000000),

                    equity REAL NOT NULL
                        CHECK (equity = 1000000),

                    trade_count INTEGER NOT NULL
                        CHECK (trade_count = 0),

                    signal_count INTEGER NOT NULL
                        CHECK (signal_count >= 0),

                    ledger_path TEXT NOT NULL UNIQUE,

                    ledger_sha256 TEXT NOT NULL,

                    committed_at TEXT NOT NULL

                )
            """)

            expected = (

                self.TICKER,

                self.model_run_id,

                self.POLICY,

                self.INITIAL_CASH,

                self.start_session,

                self.end_session
            )

            existing = db.execute("""
                SELECT
                    ticker,
                    model_run_id,
                    policy,
                    initial_cash,
                    start_session,
                    end_session
                FROM simulation_config
                WHERE id = 1
            """).fetchone()

            if existing is None:

                db.execute("""
                    INSERT INTO simulation_config
                    VALUES (1, ?, ?, ?, ?, ?, ?)
                """, expected)

            elif tuple(existing) != expected:

                raise SimulationStateError(
                    "Existing simulation configuration mismatch"
                )

    # 3. Calculate ledger file integrity hash

    @staticmethod
    def file_hash(path):

        with Path(path).open("rb") as file:

            return hashlib.file_digest(
                file,
                "sha256"
            ).hexdigest()

    # 4. Verify a completed blockchain ledger

    def verify_ledger(self, path):

        path = Path(path).resolve()

        if self.ledger_root not in path.parents:

            raise SimulationStateError(
                "Ledger outside official storage"
            )

        if not path.is_file() or path.suffix != ".jsonl":

            raise SimulationStateError(
                "Invalid ledger file"
            )

        before = self.file_hash(path)

        # Existing HashLedger loader validates the hash chain

        HashLedger.load_jsonl(path)

        after = self.file_hash(path)

        if before != after:

            raise SimulationStateError(
                "Ledger changed during verification"
            )

        return after

    # 5. Retrieve committed sessions

    def read_commits(self):

        with self.connect() as db:

            rows = db.execute("""
                SELECT *
                FROM session_commits
                ORDER BY session
            """).fetchall()

        return [
            dict(row)
            for row in rows
        ]

    # 6. Recover current simulation state

    def snapshot(self):

        commits = self.read_commits()

        completed = [
            row["session"]
            for row in commits
        ]

        if completed != self.sessions[:len(completed)]:

            raise SimulationStateError(
                "Invalid committed session sequence"
            )

        next_session = (

            self.sessions[len(completed)]

            if len(completed) < len(self.sessions)

            else None
        )

        return {

            "ticker": self.TICKER,

            "model_version": "V5",

            "model_run_id": self.model_run_id,

            "policy": self.POLICY,

            "initial_cash": self.INITIAL_CASH,

            "cash": self.INITIAL_CASH,

            "equity": self.INITIAL_CASH,

            "trade_count": 0,

            "signal_count": sum(
                row["signal_count"]
                for row in commits
            ),

            "completed_sessions": completed,

            "last_completed_session": (
                completed[-1]
                if completed
                else None
            ),

            "next_session": next_session,

            "simulation_completed": (
                next_session is None
            )
        }

    # 7. Commit one completed trading session

    def commit_session(
        self,
        session,
        *,
        cash,
        equity,
        trade_count,
        signal_count,
        has_open_position,
        has_pending_order,
        ledger_path
    ):

        session = date.fromisoformat(
            session
        ).isoformat()

        if session not in self.sessions:

            raise SimulationStateError(
                "Session outside official simulation period"
            )

        market = self.calendar.get_session(session)

        if pd.Timestamp.now(tz="UTC") < market["market_close"]:

            raise SimulationStateError(
                "Cannot commit an unfinished session"
            )

        # Official frozen CASH policy invariants

        if (
            cash != self.INITIAL_CASH
            or equity != self.INITIAL_CASH
            or trade_count != 0
            or has_open_position
            or has_pending_order
        ):

            raise SimulationStateError(
                "Official CASH policy violation"
            )

        if type(signal_count) is not int or signal_count < 0:

            raise SimulationStateError(
                "Invalid signal count"
            )

        ledger_path = Path(ledger_path).resolve()

        ledger_hash = self.verify_ledger(
            ledger_path
        )

        relative_path = str(
            ledger_path.relative_to(
                self.ledger_root
            )
        )

        values = (

            session,

            cash,

            equity,

            trade_count,

            signal_count,

            relative_path,

            ledger_hash
        )

        # Atomic database transaction

        with self.connect() as db:

            db.execute("BEGIN IMMEDIATE")

            existing = db.execute("""
                SELECT
                    session,
                    cash,
                    equity,
                    trade_count,
                    signal_count,
                    ledger_path,
                    ledger_sha256
                FROM session_commits
                WHERE session = ?
            """, (session,)).fetchone()

            if existing is not None:

                if tuple(existing) == values:

                    # Idempotent retry

                    return False

                raise SimulationStateError(
                    "Session already committed with different data"
                )

            rows = db.execute("""
                SELECT session
                FROM session_commits
                ORDER BY session
            """).fetchall()

            completed = [
                row["session"]
                for row in rows
            ]

            expected = self.sessions[
                :len(completed) + 1
            ]

            if completed + [session] != expected:

                raise SimulationStateError(
                    "Out-of-order session commit"
                )

            db.execute("""
                INSERT INTO session_commits (
                    session,
                    cash,
                    equity,
                    trade_count,
                    signal_count,
                    ledger_path,
                    ledger_sha256,
                    committed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (

                *values,

                datetime.now(
                    timezone.utc
                ).isoformat()
            ))

        return True

    # 8. Audit committed blockchain files

    def audit(self):

        self.snapshot()

        commits = self.read_commits()

        for row in commits:

            path = (
                self.ledger_root
                / row["ledger_path"]
            )

            actual_hash = self.verify_ledger(
                path
            )

            if actual_hash != row["ledger_sha256"]:

                raise SimulationStateError(
                    f"Ledger integrity mismatch: {row['session']}"
                )

        return {
            "verified_sessions": len(commits),
            "integrity": "PASSED"
        }
