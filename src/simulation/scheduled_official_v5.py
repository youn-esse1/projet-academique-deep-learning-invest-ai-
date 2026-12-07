import sqlite3
import subprocess
import sys

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal


ROOT = Path(__file__).resolve().parents[2]

STATE_PATH = (
    ROOT / "results/operational/v5/official/state.sqlite3"
)

LOG_DIR = ROOT / "logs/official_v5"

START_SESSION = "2026-11-27"
END_SESSION = "2026-12-04"

DATA_DELAY_MINUTES = 20


def read_completed_sessions():
    if not STATE_PATH.is_file():
        raise FileNotFoundError(
            "Official simulation database not found."
        )

    uri = STATE_PATH.resolve().as_uri() + "?mode=ro"

    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only = ON")

        rows = db.execute("""
            SELECT session
            FROM session_commits
            ORDER BY session
        """).fetchall()

    return [row[0] for row in rows]


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)

    log_path = LOG_DIR / "scheduler.log"

    with log_path.open("a", encoding="utf-8") as log:

        def report(message):
            now = datetime.now(timezone.utc).isoformat()
            line = f"[{now}] {message}"

            print(line, flush=True)
            print(line, file=log, flush=True)

        try:
            calendar = mcal.get_calendar("NASDAQ")

            schedule = calendar.schedule(
                start_date=START_SESSION,
                end_date=END_SESSION
            )

            sessions = (
                schedule.index.strftime("%Y-%m-%d").tolist()
            )

            completed = read_completed_sessions()

            if completed != sessions[:len(completed)]:
                raise RuntimeError(
                    "Invalid official session sequence."
                )

            if len(completed) == len(sessions):
                report("SIMULATION_COMPLETE")
                return 0

            next_session = sessions[len(completed)]

            market_close = schedule.iloc[
                len(completed)
            ]["market_close"]

            available_after = (
                market_close
                + pd.Timedelta(minutes=DATA_DELAY_MINUTES)
            )

            now = pd.Timestamp.now(tz="UTC")

            if now < available_after:
                report(
                    f"WAITING | Next session: {next_session} "
                    f"| Available after: {available_after}"
                )
                return 0

            report(f"PROCESSING | Session: {next_session}")

            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.simulation.run_official_v5",
                    "--run"
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False
            )

            completed_after = read_completed_sessions()

            if result.returncode != 0:
                report(
                    f"FAILED | Exit code: {result.returncode}"
                )
                return 1

            if next_session not in completed_after:
                report(
                    f"NOT_COMMITTED | Session: {next_session}"
                )
                return 1

            report(
                f"COMMITTED | Session: {next_session}"
            )

            report(
                f"Progress: {len(completed_after)}/{len(sessions)}"
            )

            return 0

        except Exception as error:
            report(f"ERROR | {type(error).__name__}: {error}")
            return 1


if __name__ == "__main__":
    sys.exit(main())