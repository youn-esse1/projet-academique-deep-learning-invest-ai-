
import tempfile

from pathlib import Path

from src.blockchain.ledger import HashLedger

from src.simulation.state_store import (
    OfficialSimulationState,
    SimulationStateError
)


def create_state(root):

    return OfficialSimulationState(

        path=root / "state.sqlite3",

        start_session="2025-11-26",

        end_session="2025-12-01"
    )


def create_test_ledger(state, session):

    path = state.ledger_root / f"{session}.jsonl"

    ledger = HashLedger()

    ledger.append(
        "REPLAY_SUMMARY",
        {
            "session": session,
            "synthetic_test": True,
            "cash": 1_000_000,
            "trade_count": 0
        }
    )

    ledger.save_jsonl(path)

    return path


def commit(state, session, ledger_path, cash=1_000_000):

    return state.commit_session(

        session,

        cash=cash,

        equity=cash,

        trade_count=0,

        signal_count=10,

        has_open_position=False,

        has_pending_order=False,

        ledger_path=ledger_path
    )


if __name__ == "__main__":

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp)

        # TEST 1: Fresh portfolio

        state = create_state(root)

        snapshot = state.snapshot()

        assert snapshot["cash"] == 1_000_000

        assert snapshot["trade_count"] == 0

        assert snapshot["completed_sessions"] == []

        assert snapshot["next_session"] == "2025-11-26"

        print("Fresh simulation initialization: PASSED")

        # TEST 2: Blockchain ledger before database commit

        first_ledger = create_test_ledger(
            state,
            "2025-11-26"
        )

        # Simulate restart before SQLite commit

        state = create_state(root)

        assert state.snapshot()["next_session"] == "2025-11-26"

        print("Uncommitted session recovery: PASSED")

        # TEST 3: Commit first session

        assert commit(
            state,
            "2025-11-26",
            first_ledger
        ) is True

        snapshot = state.snapshot()

        assert snapshot["completed_sessions"] == [
            "2025-11-26"
        ]

        # Thanksgiving is skipped automatically

        assert snapshot["next_session"] == "2025-11-28"

        print("Session commit: PASSED")

        print("Holiday-aware session progression: PASSED")

        # TEST 4: Restart application

        recovered = create_state(root)

        assert recovered.snapshot() == snapshot

        print("Persistent state recovery: PASSED")

        # TEST 5: Duplicate session prevention

        assert commit(

            recovered,

            "2025-11-26",

            first_ledger

        ) is False

        assert recovered.snapshot()["signal_count"] == 10

        print("Duplicate session prevention: PASSED")

        # TEST 6: Reject a CASH policy violation

        second_ledger = create_test_ledger(
            recovered,
            "2025-11-28"
        )

        try:

            commit(
                recovered,
                "2025-11-28",
                second_ledger,
                cash=990_000
            )

        except SimulationStateError:

            print("CASH policy protection: PASSED")

        else:

            raise AssertionError(
                "Invalid portfolio accepted"
            )

        # TEST 7: Reject out-of-order session

        third_ledger = create_test_ledger(
            recovered,
            "2025-12-01"
        )

        try:

            commit(
                recovered,
                "2025-12-01",
                third_ledger
            )

        except SimulationStateError:

            print("Session ordering protection: PASSED")

        else:

            raise AssertionError(
                "Out-of-order session accepted"
            )

        # TEST 8: Complete the remaining sessions

        assert commit(
            recovered,
            "2025-11-28",
            second_ledger
        )

        assert commit(
            recovered,
            "2025-12-01",
            third_ledger
        )

        final = recovered.snapshot()

        assert final["simulation_completed"]

        assert final["next_session"] is None

        assert final["cash"] == 1_000_000

        assert final["signal_count"] == 30

        print("Simulation completion: PASSED")

        # TEST 9: Ledger integrity

        audit = recovered.audit()

        assert audit["verified_sessions"] == 3

        assert audit["integrity"] == "PASSED"

        print("Blockchain integrity audit: PASSED")

        # TEST 10: Detect tampering

        with first_ledger.open("a") as file:

            file.write("\nINVALID_BLOCK\n")

        try:

            recovered.audit()

        except ValueError:

            print("Blockchain tampering detection: PASSED")

        else:

            raise AssertionError(
                "Modified blockchain accepted"
            )

    print("\nAll OfficialSimulationState tests passed.")

    print("Temporary simulation data removed.")

    print("Official portfolio was not modified.")
