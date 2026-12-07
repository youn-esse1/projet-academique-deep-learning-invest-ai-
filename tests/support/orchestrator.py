from pathlib import Path

import pandas as pd

from src.agents.prediction_v5_agent import get_market_hours


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = (
    ROOT
    / "results/experiments/v5/final_models/"
    / "20261127T040641047972Z"
)

SESSION = pd.Timestamp("2026-11-25")

SIGNAL = pd.Timestamp(
    "2026-11-25T15:00:00+00:00"
)


class FakePredictionAgent:

    def __init__(self, model_run_id):
        self.model_run_id = model_run_id

    def predict(self, features, signal_time):

        signal = pd.Timestamp(signal_time)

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
                    "profit_probability": 0.55,
                },
                "30": {
                    "predicted_net_return": 0.003,
                    "profit_probability": 0.65,
                },
                "60": {
                    "predicted_net_return": 0.005,
                    "profit_probability": 0.55,
                },
            },
        }


def prime_to_signal(orchestrator):

    market_open, _, _ = get_market_hours(
        SESSION.date()
    )

    timestamps = pd.date_range(
        start=market_open,
        end=SIGNAL - pd.Timedelta(minutes=1),
        freq="1min",
    )

    for timestamp in timestamps:

        orchestrator.on_minute_open(
            timestamp,
            50.0,
        )

        orchestrator.on_minute_close(
            timestamp,
            high=50.1,
            low=49.9,
            close=50.0,
        )

    assert orchestrator.execution.as_of == SIGNAL
    assert orchestrator.execution.position is None
