
import json
import math

import pandas as pd

from src.agents.execution_v5_agent import ExecutionV5Agent

from tests.support.agents import (
    MODEL_DIR,
    ENTRY_TIME,
    ENTRY_PRICE,
    make_buy_decision
)


ENTRY = pd.Timestamp(ENTRY_TIME)


def initialize_trade():

    agent = ExecutionV5Agent(
        MODEL_DIR,
        mode="demo"
    )

    decision = make_buy_decision()

    portfolio = agent.open_minute(
        ENTRY,
        ENTRY_PRICE
    )

    plan = agent.risk.assess(
        decision,
        portfolio=portfolio,
        entry_time=ENTRY,
        entry_price=ENTRY_PRICE
    )

    assert plan["status"] == "APPROVED"

    return agent, decision, plan


def enter_position(agent, decision, plan):

    result = agent.execute_entry(
        decision,
        plan
    )

    assert result["status"] == "FILLED"

    assert agent.position is not None

    return result


if __name__ == "__main__":

    # TEST 1: Successful purchase

    agent, decision, plan = initialize_trade()

    entry = enter_position(
        agent, decision, plan
    )

    assert math.isclose(

        agent.cash,

        1_000_000 - plan["estimated_entry_cost"],

        abs_tol=1e-6
    )

    print("BUY execution and accounting: PASSED")

    # TEST 2: Prevent duplicate purchase

    duplicate = agent.execute_entry(
        decision, plan
    )

    assert duplicate["status"] == "REJECTED"

    print("Duplicate BUY prevention: PASSED")

    # TEST 3: Time exit after 60 minutes

    planned_exit = pd.Timestamp(
        plan["planned_exit_time"]
    )

    timestamps = pd.date_range(

        start=ENTRY,

        end=planned_exit - pd.Timedelta(minutes=1),

        freq="min"
    )

    exit_trade = None

    for i, timestamp in enumerate(timestamps):

        if i > 0:

            agent.open_minute(
                timestamp, 50.0
            )

        exit_trade = agent.close_minute(

            timestamp,

            high=51.0,

            low=49.9,

            close=51.0
        )

        if i < len(timestamps) - 1:

            assert exit_trade is None

    assert exit_trade["exit_reason"] == "TIME_EXIT"

    assert exit_trade["observed_at"] == planned_exit.isoformat()

    assert agent.position is None

    assert exit_trade["net_pnl"] > 0

    print("Time exit: PASSED")

    print("Profit accounting: PASSED")

    profitable_report = agent.report()

    # TEST 4: Intraminute stop-loss

    agent, decision, plan = initialize_trade()

    enter_position(
        agent, decision, plan
    )

    trade = agent.close_minute(

        ENTRY,

        high=50.5,

        low=48.0,

        close=49.5
    )

    assert trade["exit_reason"] == "STOP_LOSS"

    assert math.isclose(

        trade["exit_price"],

        plan["stop_price"],

        abs_tol=1e-8
    )

    assert math.isclose(

        -trade["net_pnl"],

        plan["planned_risk"],

        abs_tol=1e-6
    )

    print("Stop-loss execution: PASSED")

    # TEST 5: Opening gap

    agent, decision, plan = initialize_trade()

    enter_position(
        agent, decision, plan
    )

    result = agent.close_minute(

        ENTRY,

        high=50.1,

        low=49.9,

        close=50.0
    )

    assert result is None

    next_minute = ENTRY + pd.Timedelta(minutes=1)

    agent.open_minute(
        next_minute, 48.0
    )

    trade = agent.close_minute(

        next_minute,

        high=48.2,

        low=47.9,

        close=48.1
    )

    assert trade["exit_reason"] == "STOP_GAP"

    assert trade["exit_price"] == 48.0

    assert -trade["net_pnl"] > plan["planned_risk"]

    print("Gap risk handling: PASSED")

    gap_report = agent.report()

    # TEST 6: Reject modified risk plan

    agent, decision, plan = initialize_trade()

    invalid_plan = {
        **plan,
        "quantity": plan["quantity"] + 100
    }

    result = agent.execute_entry(
        decision,
        invalid_plan
    )

    assert result["reason"] == "RISK_PLAN_MISMATCH"

    assert agent.cash == 1_000_000

    print("Modified risk plan rejection: PASSED")

    # TEST 7: Missing minute detection

    agent.close_minute(

        ENTRY,

        high=50.1,

        low=49.9,

        close=50.0
    )

    try:

        agent.open_minute(
            ENTRY + pd.Timedelta(minutes=2),
            50.0
        )

    except ValueError:

        print("Missing minute rejection: PASSED")

    else:

        raise AssertionError("Missing minute accepted")

    # TEST 8: Invalid OHLC

    agent.open_minute(
        ENTRY + pd.Timedelta(minutes=1),
        50.0
    )

    try:

        agent.close_minute(

            ENTRY + pd.Timedelta(minutes=1),

            high=49.0,

            low=48.0,

            close=50.0
        )

    except ValueError:

        print("Invalid OHLC rejection: PASSED")

    else:

        raise AssertionError("Invalid OHLC accepted")

    # TEST 9: Official capital protection

    official = ExecutionV5Agent(
        MODEL_DIR,
        mode="official"
    )

    official.open_minute(
        ENTRY, 50.0
    )

    result = official.execute_entry(
        decision, plan
    )

    assert result["status"] == "REJECTED"

    assert official.cash == 1_000_000

    assert official.position is None

    official.close_minute(

        ENTRY,

        high=50.1,

        low=49.9,

        close=50.0
    )

    print("Official portfolio protection: PASSED")

    # Final reports

    print("\n========== PROFITABLE DEMO TRADE ==========")

    print(json.dumps(
        profitable_report,
        indent=4,
        allow_nan=False
    ))

    print("\n========== GAP LOSS DEMO ==========")

    print(json.dumps(
        gap_report,
        indent=4,
        allow_nan=False
    ))

    print("\n========== OFFICIAL PORTFOLIO ==========")

    print(json.dumps(
        official.report(),
        indent=4,
        allow_nan=False
    ))

    print("\nAll Execution Agent V5 tests passed.")

    print("All transactions were simulated in memory.")

    print("No persistent official portfolio was modified.")
