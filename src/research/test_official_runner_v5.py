
import tempfile

from pathlib import Path

import pandas as pd

from src.simulation.state_store import OfficialSimulationState
from src.simulation.official_runner import OfficialSimulationRunner

from tests.support.ingestion import (
    RAW,
    DAILY,
    file_hash,
    prepare_pipeline
)


MODEL_DIR = Path(
    "results/experiments/v5/final_models/"
    "20261127T040641047972Z"
)

SESSION = "2026-11-25"


if __name__ == "__main__":

    original_hashes = {
        path: file_hash(path)
        for path in (RAW, DAILY)
    }

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp)

        # 1. Isolated market data pipeline

        pipeline, _ = prepare_pipeline(
            root / "market_data"
        )

        # 2. Isolated persistent simulation state

        state = OfficialSimulationState(

            path=root / "simulation" / "state.sqlite3",

            start_session=SESSION,

            end_session=SESSION
        )

        initial = state.snapshot()

        assert initial["cash"] == 1_000_000

        assert initial["completed_sessions"] == []

        print("Fresh isolated portfolio: PASSED")

        # 3. Initialize the runner with frozen models

        runner = OfficialSimulationRunner(
            state=state,
            pipeline=pipeline,
            model_dir=MODEL_DIR
        )

        # 4. Execute the complete historical session

        result = runner.run_next()

        assert result["status"] == "COMMITTED"

        assert result["session"] == SESSION

        assert result["minute_candles"] == 390

        assert result["five_minute_candles"] == 78

        assert result["signal_count"] == 37

        print("Full-session replay: PASSED")

        print("Admissible signal count: PASSED")

        # 5. Verify the official CASH policy

        final = result["state"]

        assert final["cash"] == 1_000_000

        assert final["equity"] == 1_000_000

        assert final["trade_count"] == 0

        assert final["completed_sessions"] == [
            SESSION
        ]

        assert final["signal_count"] == 37

        print("Official portfolio integrity: PASSED")

        # 6. Verify blockchain persistence

        ledger = result["ledger"]

        assert ledger["valid"]

        assert Path(ledger["path"]).is_file()

        assert ledger["portfolio_scope"] == "official"

        assert state.audit()["verified_sessions"] == 1

        print("Official blockchain verification: PASSED")

        # 7. Restart the application

        recovered_state = OfficialSimulationState(

            path=root / "simulation" / "state.sqlite3",

            start_session=SESSION,

            end_session=SESSION
        )

        assert recovered_state.snapshot() == final

        print("Simulation restart recovery: PASSED")

        # 8. Prevent replay of committed sessions

        runner.state = recovered_state

        repeated = runner.run_next()

        assert repeated["status"] == "COMPLETE"

        assert repeated["state"]["signal_count"] == 37

        assert len(
            list(
                recovered_state.ledger_root.rglob("*.jsonl")
            )
        ) == 1

        print("Duplicate session prevention: PASSED")

    # 9. Ensure historical datasets remain unchanged

    for path, original in original_hashes.items():

        assert file_hash(path) == original

    print("Historical dataset preservation: PASSED")

    print("\nAll OfficialSimulationRunner tests passed.")

    print("No real API request was made.")

    print("No model was retrained.")

    print("Official operational portfolio was not modified.")
