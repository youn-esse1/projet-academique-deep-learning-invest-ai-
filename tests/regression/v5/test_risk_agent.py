from copy import deepcopy

import pytest

from src.agents.risk_v5_agent import RiskV5Agent

from tests.support.agents import (
    MODEL_DIR,
    ENTRY_TIME,
    ENTRY_PRICE,
    SIGNAL_TIME,
    make_prediction,
    make_portfolio,
    make_buy_decision,
)


pytestmark = [
    pytest.mark.regression,
    pytest.mark.requires_models,
]


@pytest.fixture
def risk_context():

    if not MODEL_DIR.is_dir():
        pytest.skip("Frozen V5 model artifacts unavailable")

    risk = RiskV5Agent(
        MODEL_DIR,
        mode="demo",
    )

    official = RiskV5Agent(
        MODEL_DIR,
        mode="official",
    )

    decision = make_buy_decision()
    portfolio = make_portfolio()

    def assess(
        current_portfolio,
        current_decision=None,
        price=ENTRY_PRICE,
        time=ENTRY_TIME,
        agent=None,
    ):
        selected_agent = risk if agent is None else agent

        return selected_agent.assess(
            decision if current_decision is None
            else current_decision,
            portfolio=current_portfolio,
            entry_time=time,
            entry_price=price,
        )

    return {
        "risk": risk,
        "official": official,
        "decision": decision,
        "portfolio": portfolio,
        "assess": assess,
    }


def expect_rejection(result, reason):

    assert result["status"] == "REJECTED", result
    assert result["reason"] == reason, result
    assert result["quantity"] == 0


def test_valid_demo_position_approval(risk_context):

    portfolio = risk_context["portfolio"]
    original = deepcopy(portfolio)

    approved = risk_context["assess"](portfolio)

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


def test_official_buy_protection(risk_context):

    result = risk_context["assess"](
        risk_context["portfolio"],
        agent=risk_context["official"],
    )

    expect_rejection(
        result,
        "FROZEN_CASH_POLICY",
    )


def test_portfolio_isolation(risk_context):

    invalid = {
        **risk_context["portfolio"],
        "portfolio_scope": "official",
    }

    result = risk_context["assess"](invalid)

    expect_rejection(result, "INVALID_INPUT")


def test_existing_position_prevention(risk_context):

    invalid = {
        **risk_context["portfolio"],
        "has_open_position": True,
    }

    result = risk_context["assess"](invalid)

    expect_rejection(
        result,
        "POSITION_ALREADY_OPEN",
    )


def test_pending_order_prevention(risk_context):

    invalid = {
        **risk_context["portfolio"],
        "has_pending_order": True,
    }

    result = risk_context["assess"](invalid)

    expect_rejection(
        result,
        "PENDING_ORDER_EXISTS",
    )


def test_daily_loss_limit(risk_context):

    invalid = {
        **risk_context["portfolio"],
        "cash": 980_000.0,
        "equity": 980_000.0,
    }

    result = risk_context["assess"](invalid)

    expect_rejection(
        result,
        "DAILY_LOSS_LIMIT",
    )


def test_drawdown_limit(risk_context):

    invalid = {
        **risk_context["portfolio"],
        "cash": 900_000.0,
        "equity": 900_000.0,
        "day_start_equity": 900_000.0,
    }

    result = risk_context["assess"](invalid)

    expect_rejection(
        result,
        "DRAWDOWN_LIMIT",
    )


def test_insufficient_capital(risk_context):

    invalid = {
        **risk_context["portfolio"],
        "cash": 100.0,
        "equity": 100.0,
        "day_start_equity": 100.0,
        "peak_equity": 100.0,
    }

    result = risk_context["assess"](invalid)

    expect_rejection(
        result,
        "INSUFFICIENT_CAPITAL",
    )


def test_invalid_market_price(risk_context):

    result = risk_context["assess"](
        risk_context["portfolio"],
        price=-50,
    )

    expect_rejection(result, "INVALID_INPUT")


def test_invalid_entry_timestamp(risk_context):

    result = risk_context["assess"](
        risk_context["portfolio"],
        time="2026-11-25T20:02:00+00:00",
    )

    expect_rejection(result, "INVALID_INPUT")


def test_hold_signal_rejection(risk_context):

    hold = {
        **risk_context["decision"],
        "action": "HOLD",
    }

    result = risk_context["assess"](
        risk_context["portfolio"],
        current_decision=hold,
    )

    expect_rejection(result, "NOT_BUY_SIGNAL")


def test_stale_portfolio_rejection(risk_context):

    invalid = {
        **risk_context["portfolio"],
        "as_of": SIGNAL_TIME,
    }

    result = risk_context["assess"](invalid)

    expect_rejection(result, "INVALID_INPUT")
