
import argparse
import fcntl
import json

from pathlib import Path

import pandas as pd

from src.ingestion.incremental_ingestion import (
    IncrementalMarketDataIngestion
)

from src.simulation.state_store import (
    OfficialSimulationState
)

from src.simulation.official_runner import (
    OfficialSimulationRunner
)


MODEL_DIR = Path(
    "results/experiments/v5/final_models/"
    "20261127T040641047972Z"
)

OFFICIAL_ROOT = Path(
    "results/operational/v5/official"
)

STATE_PATH = OFFICIAL_ROOT / "state.sqlite3"

START_SESSION = "2026-11-27"

END_SESSION = "2026-12-04"


# 1. Display persistent simulation state

def display_state(state):

    snapshot = state.snapshot()

    print("\n========== OFFICIAL SIMULATION STATE ==========")

    print(
        json.dumps(
            snapshot,
            indent=4,
            default=str
        )
    )

    print("\n========== SIMULATION CALENDAR ==========")

    for session in state.sessions:

        market = state.calendar.get_session(
            session
        )

        status = (
            "COMMITTED"
            if session in snapshot["completed_sessions"]
            else "PENDING"
        )

        print(
            f"{session} | "
            f"Open: {market['market_open']} | "
            f"Close: {market['market_close']} | "
            f"{status}"
        )

    return snapshot


# 2. Execute one operational cycle

def execute(run):

    if run and (OFFICIAL_ROOT / "delayed_live.sqlite3").exists():
        raise SystemExit(
            "Delayed continuation exists. Old CASH replay is locked."
        )

    state = OfficialSimulationState(

        path=STATE_PATH,

        start_session=START_SESSION,

        end_session=END_SESSION,

        model_run_id=MODEL_DIR.name
    )

    audit = state.audit()

    print("State integrity:", audit["integrity"])

    snapshot = display_state(state)

    session = snapshot["next_session"]

    # All sessions have been processed

    if session is None:

        print("\nOfficial simulation completed.")

        return

    # Determine when session data can be processed

    market = state.calendar.get_session(
        session
    )

    ready_at = (
        market["market_close"]
        + pd.Timedelta(
            minutes=OfficialSimulationRunner.DATA_DELAY_MINUTES
        )
    )

    now = pd.Timestamp.now(tz="UTC")

    print("\n========== NEXT SESSION ==========")

    print("Current UTC time:", now)

    print("Next session:", session)

    print("Processing available after:", ready_at)

    # Status-only mode

    if not run:

        print("\nStatus mode: no market data downloaded.")

        return

    # Prevent processing unfinished sessions

    if now < ready_at:

        print("Status: WAITING_FOR_CLOSE")

        return

    # Initialize real market data ingestion

    pipeline = IncrementalMarketDataIngestion()

    # Load frozen models and official runner

    runner = OfficialSimulationRunner(

        state=state,

        pipeline=pipeline,

        model_dir=MODEL_DIR
    )

    # Process the next uncommitted session

    result = runner.run_next()

    print("\n========== OPERATIONAL RESULT ==========")

    print(
        json.dumps(
            result,
            indent=4,
            default=str
        )
    )


# 3. Main entry point

def main():

    parser = argparse.ArgumentParser(
        description="Invest AI V5 Official Simulation"
    )

    parser.add_argument(
        "--run",
        action="store_true",
        help="Process the next completed trading session"
    )

    args = parser.parse_args()

    OFFICIAL_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    lock_path = OFFICIAL_ROOT / "simulation.lock"

    # Prevent two simulation processes
    # from running simultaneously

    with lock_path.open("a") as lock:

        try:

            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB
            )

        except BlockingIOError:

            raise SystemExit(
                "Another official simulation process is running."
            )

        try:

            execute(run=args.run)

        finally:

            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_UN
            )


if __name__ == "__main__":

    main()
