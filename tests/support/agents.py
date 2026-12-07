from pathlib import Path

import pandas as pd

from src.agents.strategy_v5_agent import StrategyV5Agent
from src.agents.execution_v5_agent import ExecutionV5Agent


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = (
    ROOT
    / "results/experiments/v5/final_models/"
    / "20261127T040641047972Z"
)

SIGNAL_TIME = "2026-11-25T20:00:00+00:00"
ENTRY_TIME = "2026-11-25T20:01:00+00:00"
ENTRY_PRICE = 50.0


def make_prediction():

    return {
        "ticker": "INTC",
        "model_version": "V5",
        "model_run_id": MODEL_DIR.name,
        "signal_time": SIGNAL_TIME,
        "session": "2026-11-25",
        "predictions": {
            "15": {
                "predicted_net_return": -0.002720,
                "profit_probability": 0.266013,
            },
            "30": {
                "predicted_net_return": -0.003086,
                "profit_probability": 0.304349,
            },
            "60": {
                "predicted_net_return": -0.003459,
                "profit_probability": 0.374174,
            },
        },
    }


def make_portfolio():

    return {
        "portfolio_scope": "demo",
        "session": "2026-11-25",
        "as_of": ENTRY_TIME,
        "cash": 1_000_000.0,
        "equity": 1_000_000.0,
        "day_start_equity": 1_000_000.0,
        "peak_equity": 1_000_000.0,
        "has_open_position": False,
        "has_pending_order": False,
    }


def make_buy_decision():

    strategy = StrategyV5Agent(
        MODEL_DIR,
        mode="demo",
    )

    prediction = make_prediction()

    prediction["predictions"]["60"] = {
        "predicted_net_return": 0.005,
        "profit_probability": 0.55,
    }

    decision = strategy.decide(
        prediction,
        signal_time=SIGNAL_TIME,
        has_open_position=False,
    )

    assert decision["action"] == "BUY"

    return decision


def initialize_trade():

    agent = ExecutionV5Agent(
        MODEL_DIR,
        mode="demo",
    )

    decision = make_buy_decision()

    portfolio = agent.open_minute(
        pd.Timestamp(ENTRY_TIME),
        ENTRY_PRICE,
    )

    plan = agent.risk.assess(
        decision,
        portfolio=portfolio,
        entry_time=pd.Timestamp(ENTRY_TIME),
        entry_price=ENTRY_PRICE,
    )

    assert plan["status"] == "APPROVED"

    return agent, decision, plan


def enter_position(agent, decision, plan):

    result = agent.execute_entry(
        decision,
        plan,
    )

    assert result["status"] == "FILLED"
    assert agent.position is not None

    return result
