
from pathlib import Path
from uuid import uuid4

import pandas as pd

from src.agents.orchestrator_v5 import MultiAgentOrchestratorV5
from src.blockchain.v5_recorder import V5LedgerRecorder


MODEL_DIR = Path(
    "results/experiments/v5/final_models/"
    "20261127T040641047972Z"
)

DEMO_ROOT = Path(
    "results/operational/v5/demo/ledgers"
)

SIGNAL = pd.Timestamp("2026-11-25T17:00:00Z")


class SyntheticPredictionAgent:

    def __init__(self):
        self.model_run_id = MODEL_DIR.name

    def predict(self, features, signal_time):

        predictions = {}

        values = {
            "15": (0.002, 0.55),
            "30": (0.003, 0.65),
            "60": (0.005, 0.55)
        }

        for horizon, (net_return, probability) in values.items():

            predictions[horizon] = {
                "predicted_net_return": net_return,
                "profit_probability": probability,

                "models": {
                    "TCN": {
                        "net_return": net_return,
                        "probability": probability
                    },
                    "GRU": {
                        "net_return": net_return,
                        "probability": probability
                    }
                }
            }

        return {
            "ticker": "INTC",
            "model_version": "V5",
            "model_run_id": self.model_run_id,
            "signal_time": pd.Timestamp(signal_time).isoformat(),
            "session": "2026-11-25",
            "predictions": predictions
        }


def complete_minute(
    orchestrator,
    timestamp,
    opening=50.0,
    high=50.1,
    low=49.9,
    close=50.0
):

    orchestrator.on_minute_open(
        timestamp,
        opening
    )

    orchestrator.on_minute_close(
        timestamp,
        high=high,
        low=low,
        close=close
    )


def main():

    run_id = f"demo_synthetic_{uuid4().hex[:12]}"

    recorder = V5LedgerRecorder(
        run_id=run_id,
        mode="demo",
        output_root=DEMO_ROOT
    )

    orchestrator = MultiAgentOrchestratorV5(
        MODEL_DIR,
        mode="demo",
        prediction_agent=SyntheticPredictionAgent(),
        ledger_recorder=recorder
    )

    # Load historical features as an interface fixture.
    # The synthetic predictor does not use their values.

    features = pd.read_csv(
        "data/processed/intel_features_v5.csv"
    )

    features["bar_end"] = pd.to_datetime(
        features["bar_end"],
        utc=True
    )

    history = features.loc[
        features["session"].astype(str).str.startswith(
            "2026-11-25"
        )
        & (features["bar_end"] <= SIGNAL)
    ].copy()

    if history.empty:
        raise RuntimeError("Missing demo feature fixture")

    # Initialize market clock

    complete_minute(
        orchestrator,
        SIGNAL - pd.Timedelta(minutes=1)
    )

    # Generate synthetic BUY signal

    orchestrator.on_signal(
        history,
        SIGNAL
    )

    # Wait until the scheduled entry

    complete_minute(
        orchestrator,
        SIGNAL
    )

    # Execute BUY and trigger synthetic stop-loss

    complete_minute(
        orchestrator,
        SIGNAL + pd.Timedelta(minutes=1),
        opening=50.0,
        high=50.2,
        low=49.0,
        close=49.5
    )

    # Verify execution

    event_types = [
        event["event_type"]
        for event in orchestrator.events
    ]

    assert event_types.count("PAPER_TRADE") == 2

    assert "STOP_LOSS_TRIGGERED" in event_types

    portfolio = orchestrator.execution.snapshot()

    assert not portfolio["has_open_position"]

    assert not portfolio["has_pending_order"]

    # Finalize the separate blockchain

    result = orchestrator.finalize_ledger()

    assert result["valid"]

    assert result["portfolio_scope"] == "demo"

    print("\n========== SYNTHETIC TRADING DEMO ==========")

    print("BUY / SELL verification: PASSED")
    print("Stop-loss verification: PASSED")
    print("Blockchain integrity: PASSED")

    print("Final cash:", portfolio["cash"])
    print("Final equity:", portfolio["equity"])

    print("Ledger:", result["path"])

    print("Official portfolio was not modified.")


if __name__ == "__main__":
    main()
