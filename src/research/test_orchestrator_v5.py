
import json

import pandas as pd

from pathlib import Path

from src.agents.orchestrator_v5 import (
    MultiAgentOrchestratorV5
)

from src.agents.prediction_v5_agent import (
    get_market_hours
)


MODEL_DIR = Path(
    "results/experiments/v5/final_models/"
    "20261127T040641047972Z"
)

SESSION = pd.Timestamp("2026-11-25")

SIGNAL = pd.Timestamp(
    "2026-11-25T15:00:00+00:00"
)


# 1. Synthetic prediction agent
# Used only to test the orchestration pipeline

class FakePredictionAgent:

    def __init__(self, model_run_id):

        self.model_run_id = model_run_id

    def predict(self, features, signal_time):

        signal = pd.Timestamp(
            signal_time
        )

        session = signal.tz_convert(
            "America/New_York"
        ).date().isoformat()

        return {

            "ticker": "INTC",

            "model_version": "V5",

            "model_run_id": self.model_run_id,

            "signal_time": signal.isoformat(),

            "session": session,

            "predictions": {

                "15": {
                    "predicted_net_return": 0.002,
                    "profit_probability": 0.55
                },

                "30": {
                    "predicted_net_return": 0.003,
                    "profit_probability": 0.65
                },

                "60": {
                    "predicted_net_return": 0.005,
                    "profit_probability": 0.55
                }
            }
        }


# 2. Initialize the execution clock

def prime_to_signal(orchestrator):

    market_open, _, _ = get_market_hours(
        SESSION.date()
    )

    timestamps = pd.date_range(

        start=market_open,

        end=SIGNAL - pd.Timedelta(minutes=1),

        freq="1min"
    )

    for timestamp in timestamps:

        orchestrator.on_minute_open(
            timestamp,
            50.0
        )

        orchestrator.on_minute_close(

            timestamp,

            high=50.1,

            low=49.9,

            close=50.0
        )

    assert orchestrator.execution.as_of == SIGNAL

    assert orchestrator.execution.position is None

    print("Market clock synchronization: PASSED")


# 3. Main integration tests

if __name__ == "__main__":

    predictor = FakePredictionAgent(
        MODEL_DIR.name
    )

    demo = MultiAgentOrchestratorV5(
        MODEL_DIR,
        mode="demo",
        prediction_agent=predictor
    )

    prime_to_signal(demo)

    features = pd.DataFrame()

    # TEST 1: Clock synchronization

    invalid = demo.on_signal(
        features,
        SIGNAL + pd.Timedelta(minutes=5)
    )

    assert invalid["reason"] == "SIGNAL_CLOCK_MISMATCH"

    print("Signal clock protection: PASSED")

    # TEST 2: Strategy decision and pending order

    result = demo.on_signal(
        features,
        SIGNAL
    )

    decision = result["payload"]["decision"]

    assert decision["action"] == "BUY"

    assert decision["horizon_min"] == 60

    assert demo.pending_order is not None

    print("Prediction -> Strategy: PASSED")

    print("Pending order creation: PASSED")

    # TEST 3: Duplicate signal protection

    duplicate = demo.on_signal(
        features,
        SIGNAL
    )

    assert duplicate["reason"] == "PENDING_ORDER_EXISTS"

    print("Pending order protection: PASSED")

    # TEST 4: Wait for the required entry minute

    waiting = demo.on_minute_open(
        SIGNAL,
        50.0
    )

    assert (
        waiting["order_result"]["status"]
        == "WAITING"
    )

    assert demo.execution.position is None

    demo.on_minute_close(

        SIGNAL,

        high=50.1,

        low=49.9,

        close=50.0
    )

    print("One-minute execution delay: PASSED")

    # TEST 5: Risk approval and execution

    entry_time = SIGNAL + pd.Timedelta(minutes=1)

    entry = demo.on_minute_open(
        entry_time,
        50.0
    )

    assert entry["order_result"]["status"] == "FILLED"

    assert demo.execution.position is not None

    assert demo.pending_order is None

    print("Strategy -> Risk -> Execution: PASSED")

    # TEST 6: Stop-loss management

    exit_result = demo.on_minute_close(

        entry_time,

        high=50.2,

        low=49.0,

        close=49.5
    )

    assert exit_result["status"] == "TRADE_CLOSED"

    trade = exit_result["trade"]

    assert trade["exit_reason"] == "STOP_LOSS"

    assert demo.execution.position is None

    assert len(demo.execution.trades) == 1

    print("Execution -> Stop-loss: PASSED")

    # TEST 7: Portfolio accounting

    report = demo.report()["portfolio"]

    assert report["trades"] == 1

    assert report["cash"] < 1_000_000

    assert abs(
        report["total_pnl"] - report["realized_pnl"]
    ) < 1e-6

    print("Orchestrated portfolio accounting: PASSED")

    # TEST 8: Official portfolio isolation

    official = MultiAgentOrchestratorV5(
        MODEL_DIR,
        mode="official",
        prediction_agent=predictor
    )

    prime_to_signal(official)

    result = official.on_signal(
        features,
        SIGNAL
    )

    assert (
        result["payload"]["decision"]["action"]
        == "HOLD"
    )

    assert official.pending_order is None

    official.on_minute_open(
        SIGNAL,
        50.0
    )

    official.on_minute_close(
        SIGNAL,
        high=50.1,
        low=49.9,
        close=50.0
    )

    official_report = official.report()

    assert (
        official_report["portfolio"]["cash"]
        == 1_000_000
    )

    assert (
        official_report["portfolio"]["trades"]
        == 0
    )

    print("Official portfolio isolation: PASSED")

    # TEST 9: Event sequence

    event_types = [
    event["event_type"]
    for event in demo.events
    ]

    expected_events = {
        "MARKET_DATA_RECEIVED",
        "PREDICTION",
        "STRATEGY_DECISION",
        "RISK_DECISION",
        "ORDER_SUBMITTED",
        "PAPER_TRADE",
        "PORTFOLIO_MARK",
        "STOP_LOSS_TRIGGERED"
    }

    assert expected_events.issubset(
        set(event_types)
    )

    sequences = [
        event["sequence"]
        for event in demo.events
    ]

    assert sequences == list(
        range(1, len(sequences) + 1)
    )

    print("Structured agent events: PASSED")

    # Final reports

    print("\n========== DEMO SYSTEM REPORT ==========")

    print(json.dumps(
        demo.report(),
        indent=4,
        allow_nan=False
    ))

    print("\n========== LAST DEMO TRADE ==========")

    print(json.dumps(
        trade,
        indent=4,
        allow_nan=False
    ))

    print("\n========== OFFICIAL SYSTEM REPORT ==========")

    print(json.dumps(
        official.report(),
        indent=4,
        allow_nan=False
    ))

    print("\nAll Multi-Agent Orchestrator V5 tests passed.")

    print("Synthetic prediction used for integration testing.")

    print("No real orders were sent.")

    print("No persistent blockchain was modified.")
