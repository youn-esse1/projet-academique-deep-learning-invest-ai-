
import json

from copy import deepcopy

from src.agents.risk_v5_agent import RiskV5Agent
from src.agents.strategy_v5_agent import StrategyV5Agent

from tests.support.agents import (
    MODEL_DIR,
    SIGNAL_TIME,
    make_prediction
)


ENTRY_TIME = "2026-11-25T20:01:00+00:00"

ENTRY_PRICE = 50.0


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
        "has_pending_order": False
    }


def make_buy_decision():

    strategy = StrategyV5Agent(
        MODEL_DIR,
        mode="demo"
    )

    prediction = make_prediction()

    prediction["predictions"]["60"] = {
        "predicted_net_return": 0.005,
        "profit_probability": 0.55
    }

    decision = strategy.decide(
        prediction,
        signal_time=SIGNAL_TIME,
        has_open_position=False
    )

    assert decision["action"] == "BUY"

    return decision


if __name__ == "__main__":

    risk = RiskV5Agent(
        MODEL_DIR,
        mode="demo"
    )

    official = RiskV5Agent(
        MODEL_DIR,
        mode="official"
    )

    decision = make_buy_decision()

    portfolio = make_portfolio()

    def assess(
        current_portfolio,
        current_decision=None,
        price=ENTRY_PRICE,
        time=ENTRY_TIME,
        agent=risk
    ):

        return agent.assess(
            decision if current_decision is None
            else current_decision,
            portfolio=current_portfolio,
            entry_time=time,
            entry_price=price
        )

    def expect_rejection(name, reason, result):

        assert result["status"] == "REJECTED", result

        assert result["reason"] == reason, result

        assert result["quantity"] == 0

        print(f"{name}: PASSED")

    # Test 1: Valid demo position

    original = deepcopy(portfolio)

    approved = assess(portfolio)

    assert approved["status"] == "APPROVED"

    assert approved["quantity"] > 0

    assert (
        approved["estimated_entry_cost"]
        <= portfolio["equity"] * 0.20
    )

    assert (
        approved["planned_risk"]
        <= portfolio["equity"] * 0.005
    )

    assert portfolio == original

    print("Position sizing and no mutation: PASSED")

    # Test 2: Official policy protection

    expect_rejection(
        "Official BUY protection",
        "FROZEN_CASH_POLICY",
        assess(portfolio, agent=official)
    )

    # Test 3: Portfolio isolation

    invalid = {
        **portfolio,
        "portfolio_scope": "official"
    }

    expect_rejection(
        "Portfolio isolation",
        "INVALID_INPUT",
        assess(invalid)
    )

    # Test 4: Existing position

    invalid = {
        **portfolio,
        "has_open_position": True
    }

    expect_rejection(
        "Duplicate position prevention",
        "POSITION_ALREADY_OPEN",
        assess(invalid)
    )

    # Test 5: Pending order

    invalid = {
        **portfolio,
        "has_pending_order": True
    }

    expect_rejection(
        "Pending order prevention",
        "PENDING_ORDER_EXISTS",
        assess(invalid)
    )

    # Test 6: Daily loss limit

    invalid = {
        **portfolio,
        "cash": 980_000.0,
        "equity": 980_000.0
    }

    expect_rejection(
        "Daily loss limit",
        "DAILY_LOSS_LIMIT",
        assess(invalid)
    )

    # Test 7: Drawdown limit

    invalid = {
        **portfolio,
        "cash": 900_000.0,
        "equity": 900_000.0,
        "day_start_equity": 900_000.0
    }

    expect_rejection(
        "Drawdown limit",
        "DRAWDOWN_LIMIT",
        assess(invalid)
    )

    # Test 8: Insufficient capital

    invalid = {
        **portfolio,
        "cash": 100.0,
        "equity": 100.0,
        "day_start_equity": 100.0,
        "peak_equity": 100.0
    }

    expect_rejection(
        "Insufficient capital",
        "INSUFFICIENT_CAPITAL",
        assess(invalid)
    )

    # Test 9: Invalid market price

    expect_rejection(
        "Invalid price",
        "INVALID_INPUT",
        assess(portfolio, price=-50)
    )

    # Test 10: Unexpected entry time

    expect_rejection(
        "Entry timestamp validation",
        "INVALID_INPUT",
        assess(
            portfolio,
            time="2026-11-25T20:02:00+00:00"
        )
    )

    # Test 11: HOLD signal

    hold = {
        **decision,
        "action": "HOLD"
    }

    expect_rejection(
        "HOLD signal rejection",
        "NOT_BUY_SIGNAL",
        assess(portfolio, current_decision=hold)
    )

    # Test 12: Stale portfolio

    invalid = {
        **portfolio,
        "as_of": SIGNAL_TIME
    }

    expect_rejection(
        "Stale portfolio rejection",
        "INVALID_INPUT",
        assess(invalid)
    )

    print("\n========== APPROVED RISK PLAN ==========")

    print(json.dumps(
        approved,
        indent=4,
        allow_nan=False
    ))

    print("\nAll Risk Agent V5 tests passed.")

    print("No orders were executed.")
    print("Official portfolio was not modified.")
