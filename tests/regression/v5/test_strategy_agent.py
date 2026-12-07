from copy import deepcopy

import pytest

from src.agents.strategy_v5_agent import StrategyV5Agent

from tests.support.agents import (
    MODEL_DIR,
    SIGNAL_TIME,
    make_prediction,
)


pytestmark = [
    pytest.mark.regression,
    pytest.mark.requires_models,
]


@pytest.fixture
def strategy_agents():

    if not MODEL_DIR.is_dir():
        pytest.skip("Frozen V5 model artifacts unavailable")

    official = StrategyV5Agent(
        MODEL_DIR,
        mode="official",
    )

    demo = StrategyV5Agent(
        MODEL_DIR,
        mode="demo",
    )

    return official, demo


def decide(agent, prediction, position=False):

    return agent.decide(
        prediction,
        signal_time=SIGNAL_TIME,
        has_open_position=position,
    )


def test_official_cash_policy(strategy_agents):

    official, _ = strategy_agents

    prediction = make_prediction()

    result = decide(official, prediction)

    assert result["action"] == "HOLD"
    assert result["reason"] == "FROZEN_CASH_POLICY"


def test_negative_return_rejection(strategy_agents):

    _, demo = strategy_agents

    prediction = make_prediction()

    result = decide(demo, prediction)

    assert result["action"] == "HOLD"


def test_demo_horizon_selection(strategy_agents):

    _, demo = strategy_agents

    prediction = make_prediction()

    synthetic = deepcopy(prediction)

    synthetic["predictions"]["30"] = {
        "predicted_net_return": 0.003,
        "profit_probability": 0.65,
    }

    synthetic["predictions"]["60"] = {
        "predicted_net_return": 0.005,
        "profit_probability": 0.55,
    }

    result = decide(demo, synthetic)

    assert result["action"] == "BUY"
    assert result["horizon_min"] == 60
    assert result["portfolio_scope"] == "demo"


def test_official_policy_cannot_be_bypassed(strategy_agents):

    official, _ = strategy_agents

    prediction = make_prediction()
    synthetic = deepcopy(prediction)

    synthetic["predictions"]["30"] = {
        "predicted_net_return": 0.003,
        "profit_probability": 0.65,
    }

    synthetic["predictions"]["60"] = {
        "predicted_net_return": 0.005,
        "profit_probability": 0.55,
    }

    result = decide(official, synthetic)

    assert result["action"] == "HOLD"


def test_existing_position_prevention(strategy_agents):

    _, demo = strategy_agents

    prediction = make_prediction()
    synthetic = deepcopy(prediction)

    synthetic["predictions"]["30"] = {
        "predicted_net_return": 0.003,
        "profit_probability": 0.65,
    }

    synthetic["predictions"]["60"] = {
        "predicted_net_return": 0.005,
        "profit_probability": 0.55,
    }

    result = decide(
        demo,
        synthetic,
        position=True,
    )

    assert result["action"] == "HOLD"
    assert result["reason"] == "POSITION_ALREADY_OPEN"


def test_invalid_probability_rejection(strategy_agents):

    _, demo = strategy_agents

    prediction = make_prediction()
    synthetic = deepcopy(prediction)

    synthetic["predictions"]["30"] = {
        "predicted_net_return": 0.003,
        "profit_probability": 0.65,
    }

    synthetic["predictions"]["60"] = {
        "predicted_net_return": 0.005,
        "profit_probability": 1.5,
    }

    result = decide(demo, synthetic)

    assert result["reason"] == "INVALID_PREDICTION"


def test_stale_prediction_rejection(strategy_agents):

    _, demo = strategy_agents

    prediction = make_prediction()
    synthetic = deepcopy(prediction)

    synthetic["predictions"]["30"] = {
        "predicted_net_return": 0.003,
        "profit_probability": 0.65,
    }

    synthetic["predictions"]["60"] = {
        "predicted_net_return": 0.005,
        "profit_probability": 0.55,
    }

    synthetic["signal_time"] = (
        "2026-11-25T19:55:00+00:00"
    )

    result = decide(demo, synthetic)

    assert result["reason"] == "INVALID_PREDICTION"


def test_missing_prediction_handling(strategy_agents):

    _, demo = strategy_agents

    result = decide(demo, None)

    assert result["action"] == "HOLD"
    assert result["reason"] == "NO_PREDICTION"
