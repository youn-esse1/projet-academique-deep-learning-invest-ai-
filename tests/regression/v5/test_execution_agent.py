import math

import pandas as pd
import pytest

from src.agents.execution_v5_agent import ExecutionV5Agent

from tests.support.agents import (
    MODEL_DIR,
    ENTRY_TIME,
    ENTRY_PRICE,
    initialize_trade,
    enter_position,
)


pytestmark = [
    pytest.mark.regression,
    pytest.mark.requires_models,
]


@pytest.fixture(autouse=True)
def require_models():

    if not MODEL_DIR.is_dir():
        pytest.skip("Frozen V5 model artifacts unavailable")


def test_successful_buy_and_accounting():

    agent, decision, plan = initialize_trade()

    enter_position(agent, decision, plan)

    assert math.isclose(
        agent.cash,
        1_000_000 - plan["estimated_entry_cost"],
        abs_tol=1e-6,
    )

    assert agent.position is not None


def test_duplicate_buy_prevention():

    agent, decision, plan = initialize_trade()

    enter_position(agent, decision, plan)

    duplicate = agent.execute_entry(
        decision,
        plan,
    )

    assert duplicate["status"] == "REJECTED"


def test_time_exit_after_60_minutes():

    agent, decision, plan = initialize_trade()

    enter_position(agent, decision, plan)

    planned_exit = pd.Timestamp(
        plan["planned_exit_time"]
    )

    timestamps = pd.date_range(
        start=pd.Timestamp(ENTRY_TIME),
        end=planned_exit - pd.Timedelta(minutes=1),
        freq="min",
    )

    exit_trade = None

    for i, timestamp in enumerate(timestamps):

        if i > 0:
            agent.open_minute(timestamp, 50.0)

        exit_trade = agent.close_minute(
            timestamp,
            high=51.0,
            low=49.9,
            close=51.0,
        )

        if i < len(timestamps) - 1:
            assert exit_trade is None

    assert exit_trade is not None
    assert exit_trade["exit_reason"] == "TIME_EXIT"

    assert (
        exit_trade["observed_at"]
        == planned_exit.isoformat()
    )

    assert agent.position is None
    assert exit_trade["net_pnl"] > 0


def test_intraminute_stop_loss():

    agent, decision, plan = initialize_trade()

    enter_position(agent, decision, plan)

    trade = agent.close_minute(
        pd.Timestamp(ENTRY_TIME),
        high=50.5,
        low=48.0,
        close=49.5,
    )

    assert trade["exit_reason"] == "STOP_LOSS"

    assert math.isclose(
        trade["exit_price"],
        plan["stop_price"],
        abs_tol=1e-8,
    )

    assert math.isclose(
        -trade["net_pnl"],
        plan["planned_risk"],
        abs_tol=1e-6,
    )


def test_opening_gap_stop():

    agent, decision, plan = initialize_trade()

    enter_position(agent, decision, plan)

    result = agent.close_minute(
        pd.Timestamp(ENTRY_TIME),
        high=50.1,
        low=49.9,
        close=50.0,
    )

    assert result is None

    next_minute = (
        pd.Timestamp(ENTRY_TIME)
        + pd.Timedelta(minutes=1)
    )

    agent.open_minute(
        next_minute,
        48.0,
    )

    trade = agent.close_minute(
        next_minute,
        high=48.2,
        low=47.9,
        close=48.1,
    )

    assert trade["exit_reason"] == "STOP_GAP"
    assert trade["exit_price"] == 48.0

    assert -trade["net_pnl"] > plan["planned_risk"]


def test_modified_risk_plan_rejected():

    agent, decision, plan = initialize_trade()

    invalid_plan = {
        **plan,
        "quantity": plan["quantity"] + 100,
    }

    result = agent.execute_entry(
        decision,
        invalid_plan,
    )

    assert result["reason"] == "RISK_PLAN_MISMATCH"
    assert agent.cash == 1_000_000


def test_missing_minute_rejected():

    agent, _, _ = initialize_trade()

    entry = pd.Timestamp(ENTRY_TIME)

    agent.close_minute(
        entry,
        high=50.1,
        low=49.9,
        close=50.0,
    )

    with pytest.raises(ValueError):
        agent.open_minute(
            entry + pd.Timedelta(minutes=2),
            50.0,
        )


def test_invalid_ohlc_rejected():

    agent, _, _ = initialize_trade()

    entry = pd.Timestamp(ENTRY_TIME)

    agent.close_minute(
        entry,
        high=50.1,
        low=49.9,
        close=50.0,
    )

    next_minute = entry + pd.Timedelta(minutes=1)

    agent.open_minute(
        next_minute,
        50.0,
    )

    with pytest.raises(ValueError):
        agent.close_minute(
            next_minute,
            high=49.0,
            low=48.0,
            close=50.0,
        )


def test_official_capital_protection():

    _, decision, plan = initialize_trade()

    official = ExecutionV5Agent(
        MODEL_DIR,
        mode="official",
    )

    entry = pd.Timestamp(ENTRY_TIME)

    official.open_minute(
        entry,
        ENTRY_PRICE,
    )

    result = official.execute_entry(
        decision,
        plan,
    )

    assert result["status"] == "REJECTED"
    assert official.cash == 1_000_000
    assert official.position is None

    official.close_minute(
        entry,
        high=50.1,
        low=49.9,
        close=50.0,
    )
