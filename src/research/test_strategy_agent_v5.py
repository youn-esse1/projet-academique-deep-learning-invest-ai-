
import json

from copy import deepcopy
from pathlib import Path

from src.agents.strategy_v5_agent import StrategyV5Agent


MODEL_DIR = Path(
    "results/experiments/v5/final_models/"
    "20261127T040641047972Z"
)

SIGNAL_TIME = "2026-11-25T20:00:00+00:00"


def make_prediction():

    # Test fixture based on the last prediction example

    return {
        "ticker": "INTC",
        "model_version": "V5",
        "model_run_id": MODEL_DIR.name,
        "signal_time": SIGNAL_TIME,
        "session": "2026-11-25",

        "predictions": {

            "15": {
                "predicted_net_return": -0.002720,
                "profit_probability": 0.266013
            },

            "30": {
                "predicted_net_return": -0.003086,
                "profit_probability": 0.304349
            },

            "60": {
                "predicted_net_return": -0.003459,
                "profit_probability": 0.374174
            }
        }
    }


def decide(agent, prediction, position=False):

    return agent.decide(
        prediction,
        signal_time=SIGNAL_TIME,
        has_open_position=position
    )


if __name__ == "__main__":

    official = StrategyV5Agent(
        MODEL_DIR,
        mode="official"
    )

    demo = StrategyV5Agent(
        MODEL_DIR,
        mode="demo"
    )

    prediction = make_prediction()

    # Test 1: Official cash policy

    result = decide(official, prediction)

    assert result["action"] == "HOLD"

    assert result["reason"] == "FROZEN_CASH_POLICY"

    print("Official cash policy: PASSED")

    # Test 2: No profitable forecast

    result = decide(demo, prediction)

    assert result["action"] == "HOLD"

    print("Negative return rejection: PASSED")

    # Test 3: Synthetic positive forecasts

    synthetic = deepcopy(prediction)

    synthetic["predictions"]["30"] = {
        "predicted_net_return": 0.003,
        "profit_probability": 0.65
    }

    synthetic["predictions"]["60"] = {
        "predicted_net_return": 0.005,
        "profit_probability": 0.55
    }

    result = decide(demo, synthetic)

    assert result["action"] == "BUY"

    assert result["horizon_min"] == 60

    assert result["portfolio_scope"] == "demo"

    print("Demo horizon selection: PASSED")

    # Test 4: Official policy cannot be bypassed

    result = decide(official, synthetic)

    assert result["action"] == "HOLD"

    print("Official policy protection: PASSED")

    # Test 5: Existing position

    result = decide(demo, synthetic, position=True)

    assert result["action"] == "HOLD"

    assert result["reason"] == "POSITION_ALREADY_OPEN"

    print("Duplicate position prevention: PASSED")

    # Test 6: Invalid probability

    invalid = deepcopy(synthetic)

    invalid["predictions"]["60"][
        "profit_probability"
    ] = 1.5

    result = decide(demo, invalid)

    assert result["reason"] == "INVALID_PREDICTION"

    print("Invalid probability rejection: PASSED")

    # Test 7: Stale prediction

    stale = deepcopy(synthetic)

    stale["signal_time"] = "2026-11-25T19:55:00+00:00"

    result = decide(demo, stale)

    assert result["reason"] == "INVALID_PREDICTION"

    print("Stale prediction rejection: PASSED")

    # Test 8: Missing prediction

    result = decide(demo, None)

    assert result["action"] == "HOLD"

    assert result["reason"] == "NO_PREDICTION"

    print("Missing prediction handling: PASSED")

    print("\n========== OFFICIAL DECISION ==========")

    print(json.dumps(
        decide(official, prediction),
        indent=4,
        allow_nan=False
    ))

    print("\n========== SYNTHETIC DEMO DECISION ==========")

    print(json.dumps(
        decide(demo, synthetic),
        indent=4,
        allow_nan=False
    ))

    print("\nAll Strategy Agent V5 tests passed.")

    print("No orders were executed.")

    print("Official portfolio was not modified.")
