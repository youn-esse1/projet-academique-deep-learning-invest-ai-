
import hashlib
import tempfile

from pathlib import Path

import pandas as pd

from src.blockchain.ledger import HashLedger

from src.blockchain.v5_recorder import V5LedgerRecorder

from src.agents.orchestrator_v5 import (
    MultiAgentOrchestratorV5
)

from tests.support.orchestrator import (
    MODEL_DIR,
    SESSION,
    SIGNAL,
    FakePredictionAgent,
    prime_to_signal
)


V4_PATH = Path(
    "results/experiments/tcn_v4_full_validation_blockchain/"
    "ledger_v4_20261127T005832_9753e798.jsonl"
)


def sha256(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def run_demo(root):

    recorder = V5LedgerRecorder(
        run_id="v5_demo_orchestrator_test_001",
        mode="demo",
        output_root=root
    )

    predictor = FakePredictionAgent(
        MODEL_DIR.name
    )

    orchestrator = MultiAgentOrchestratorV5(
        MODEL_DIR,
        mode="demo",
        prediction_agent=predictor,
        ledger_recorder=recorder
    )

    prime_to_signal(orchestrator)

    features = pd.DataFrame()

    # 1. Prediction and strategy

    result = orchestrator.on_signal(
        features,
        SIGNAL
    )

    assert result["payload"]["decision"]["action"] == "BUY"

    assert len(recorder.ledger.blocks) == 3

    print("Prediction and strategy recording: PASSED")

    # 2. Wait for the next minute

    orchestrator.on_minute_open(
        SIGNAL,
        50.0
    )

    orchestrator.on_minute_close(
        SIGNAL,
        high=50.1,
        low=49.9,
        close=50.0
    )

    # 3. Risk approval and BUY execution

    entry_time = SIGNAL + pd.Timedelta(minutes=1)

    entry = orchestrator.on_minute_open(
        entry_time,
        50.0
    )

    assert entry["order_result"]["status"] == "FILLED"

    assert orchestrator.execution.position is not None

    print("Risk and BUY events recording: PASSED")

    # 4. Stop-loss and SELL

    exit_result = orchestrator.on_minute_close(

        entry_time,

        high=50.2,

        low=49.0,

        close=49.5
    )

    assert exit_result["status"] == "TRADE_CLOSED"

    assert orchestrator.execution.position is None

    print("SELL and stop-loss recording: PASSED")

    # 5. Finalize ledger

    result = orchestrator.finalize_ledger()

    assert result["status"] == "FINALIZED"

    assert result["valid"] is True

    assert result["blocks"] == 11

    print("Orchestrator ledger finalization: PASSED")

    # 6. Reload persisted ledger

    path = Path(result["path"])

    loaded = HashLedger.load_jsonl(path)

    assert loaded.verify()

    blocks = loaded.blocks

    event_types = [
        block["event_type"]
        for block in blocks
    ]

    expected = [
        "MARKET_DATA_RECEIVED",
        "PREDICTION",
        "STRATEGY_DECISION",
        "RISK_DECISION",
        "ORDER_SUBMITTED",
        "PAPER_TRADE",
        "PORTFOLIO_MARK",
        "STOP_LOSS_TRIGGERED",
        "PAPER_TRADE",
        "PORTFOLIO_MARK",
        "REPLAY_SUMMARY"
    ]

    assert event_types == expected

    # 7. Verify block metadata

    for block in blocks:

        details = block["details"]

        assert details["schema_version"] == "V5"

        assert details["run_id"] == recorder.run_id

        assert details["portfolio_scope"] == "demo"

    # 8. Verify event chronology

    timestamps = pd.to_datetime(
        [
            block["timestamp_utc"]
            for block in blocks
        ],
        utc=True
    )

    assert timestamps.is_monotonic_increasing

    # 9. Verify SHA-256

    assert sha256(path) == result["sha256"]

    print("Persisted chain verification: PASSED")

    print("Event order verification: PASSED")

    print("Event metadata verification: PASSED")

    return result


def run_official(root):

    recorder = V5LedgerRecorder(
        run_id="v5_official_orchestrator_test_001",
        mode="official",
        output_root=root
    )

    predictor = FakePredictionAgent(
        MODEL_DIR.name
    )

    orchestrator = MultiAgentOrchestratorV5(
        MODEL_DIR,
        mode="official",
        prediction_agent=predictor,
        ledger_recorder=recorder
    )

    prime_to_signal(orchestrator)

    result = orchestrator.on_signal(
        pd.DataFrame(),
        SIGNAL
    )

    assert result["payload"]["decision"]["action"] == "HOLD"

    orchestrator.on_minute_open(
        SIGNAL,
        50.0
    )

    orchestrator.on_minute_close(
        SIGNAL,
        high=50.1,
        low=49.9,
        close=50.0
    )

    finalized = orchestrator.finalize_ledger()

    loaded = HashLedger.load_jsonl(
        finalized["path"]
    )

    event_types = [
        block["event_type"]
        for block in loaded.blocks
    ]

    assert "PREDICTION" in event_types

    assert "STRATEGY_DECISION" in event_types

    assert "PAPER_TRADE" not in event_types

    assert "ORDER_SUBMITTED" not in event_types

    assert finalized["valid"] is True

    assert orchestrator.execution.cash == 1_000_000

    print("Official ledger isolation: PASSED")

    return finalized


# 10. Main

if __name__ == "__main__":

    original_hash = sha256(V4_PATH)

    original = HashLedger.load_jsonl(V4_PATH)

    assert original.verify()

    print("Original V4 integrity before test: PASSED")

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp) / "v5_blockchain"

        demo_result = run_demo(root)

        official_result = run_official(root)

        assert (
            demo_result["portfolio_scope"]
            == "demo"
        )

        assert (
            official_result["portfolio_scope"]
            == "official"
        )

        assert (
            demo_result["path"]
            != official_result["path"]
        )

    # Verify V4 is unchanged

    final_hash = sha256(V4_PATH)

    assert final_hash == original_hash

    assert HashLedger.load_jsonl(V4_PATH).verify()

    print("Original V4 preservation: PASSED")

    print("\n========== INTEGRATION SUMMARY ==========")

    print("Demo blocks:", demo_result["blocks"])

    print("Official blocks:", official_result["blocks"])

    print("Demo SHA-256:", demo_result["sha256"])

    print("Official SHA-256:", official_result["sha256"])

    print("\nAll Orchestrator + HashLedger V5 tests passed.")

    print("V4 original ledger remains unchanged.")

    print("No persistent official portfolio was modified.")
