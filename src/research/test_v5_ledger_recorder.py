
import hashlib
import json
import tempfile

from pathlib import Path

from src.blockchain.ledger import HashLedger

from src.blockchain.v5_recorder import V5LedgerRecorder


V4_PATH = Path(
    "results/experiments/tcn_v4_full_validation_blockchain/"
    "ledger_v4_20261127T005832_9753e798.jsonl"
)


def file_hash(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


if __name__ == "__main__":

    # Preserve original V4 fingerprint

    original_v4_hash = file_hash(V4_PATH)

    original_v4 = HashLedger.load_jsonl(
        V4_PATH
    )

    assert original_v4.verify()

    # Use an isolated temporary directory

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp) / "v5"

        recorder = V5LedgerRecorder(
            run_id="v5_demo_test_001",
            mode="demo",
            output_root=root
        )

        # TEST 1: Append events

        recorder.append(
            "PREDICTION",
            "prediction",
            {
                "ticker": "INTC",
                "model_version": "V5"
            },
            timestamp="2026-11-27T10:00:00+00:00"
        )

        recorder.append(
            "STRATEGY_DECISION",
            "strategy",
            {
                "action": "BUY",
                "horizon": 60
            },
            timestamp="2026-11-27T10:00:00+00:00"
        )

        recorder.append(
            "RISK_DECISION",
            "risk",
            {
                "status": "APPROVED",
                "quantity": 100
            },
            timestamp="2026-11-27T10:01:00+00:00"
        )

        recorder.append(
            "PAPER_TRADE",
            "execution",
            {
                "side": "BUY",
                "quantity": 100,
                "price": 50.0
            },
            timestamp="2026-11-27T10:01:00+00:00"
        )

        assert recorder.verify()

        assert len(recorder.ledger.blocks) == 4

        print("Event recording: PASSED")

        # TEST 2: Metadata consistency

        for block in recorder.ledger.blocks:

            details = block["details"]

            assert details["run_id"] == "v5_demo_test_001"

            assert details["portfolio_scope"] == "demo"

            assert details["schema_version"] == "V5"

        print("V5 metadata validation: PASSED")

        # TEST 3: Reject NaN

        try:

            recorder.append(
                "PREDICTION",
                "prediction",
                {"value": float("nan")}
            )

        except ValueError:

            print("Non-finite data rejection: PASSED")

        else:

            raise AssertionError("NaN was accepted")

        # TEST 4: Reject naive timestamps

        try:

            recorder.append(
                "PREDICTION",
                "prediction",
                {"ticker": "INTC"},
                timestamp="2026-11-27T10:00:00"
            )

        except ValueError:

            print("Timezone validation: PASSED")

        else:

            raise AssertionError("Naive timestamp accepted")

        # TEST 5: Reject unknown event types

        try:

            recorder.append(
                "UNKNOWN_EVENT",
                "prediction",
                {}
            )

        except ValueError:

            print("Event type validation: PASSED")

        else:

            raise AssertionError("Unknown event accepted")

        # TEST 6: Finalize

        result = recorder.finalize(
            summary={
                "total_events_before_summary": 4,
                "strategy": "demo"
            },
            timestamp="2026-11-27T10:02:00+00:00"
        )

        assert result["status"] == "FINALIZED"

        assert result["valid"] is True

        assert result["blocks"] == 5

        print("Ledger finalization: PASSED")

        # TEST 7: Reload persisted ledger

        loaded = HashLedger.load_jsonl(
            result["path"]
        )

        assert loaded.verify()

        assert len(loaded.blocks) == 5

        print("Disk reload and verification: PASSED")

        # TEST 8: SHA-256

        assert file_hash(
            Path(result["path"])
        ) == result["sha256"]

        print("File SHA-256 verification: PASSED")

        # TEST 9: No append after finalization

        try:

            recorder.append(
                "PREDICTION",
                "prediction",
                {}
            )

        except RuntimeError:

            print("Finalized ledger protection: PASSED")

        else:

            raise AssertionError("Append after finalization")

        # TEST 10: Prevent overwriting an existing run

        try:

            V5LedgerRecorder(
                run_id="v5_demo_test_001",
                mode="demo",
                output_root=root
            )

        except FileExistsError:

            print("Run overwrite protection: PASSED")

        else:

            raise AssertionError("Existing run was reused")

        # TEST 11: Official/demo isolation

        official = V5LedgerRecorder(
            run_id="v5_official_test_001",
            mode="official",
            output_root=root
        )

        official.append(
            "STRATEGY_DECISION",
            "strategy",
            {"action": "HOLD"}
        )

        assert official.verify()

        assert recorder.run_dir != official.run_dir

        print("Portfolio scope isolation: PASSED")

    # Verify original V4 file is untouched

    final_v4_hash = file_hash(V4_PATH)

    assert final_v4_hash == original_v4_hash

    assert HashLedger.load_jsonl(
        V4_PATH
    ).verify()

    print("Original V4 preservation: PASSED")

    print("\nAll V5 Ledger Recorder tests passed.")

    print("Original V4 ledger remains unchanged.")
