
import json
import math

from pathlib import Path
from numbers import Real

import pandas as pd

from src.agents.trading_policy_v5 import (
    ACTIVE, CASH, DELAYED, RANKED, RANKED_THRESHOLD, RANKED_HORIZON,
    resolve_policy, is_active_signal, is_delayed_signal, is_ranked_signal
)

from src.agents.prediction_v5_agent import get_market_hours


class RiskV5Agent:

    FEE = 0.001
    SLIPPAGE = 0.0005

    MAX_ALLOCATION = 0.20
    RISK_PER_TRADE = 0.005

    STOP_LOSS = 0.015

    MAX_DAILY_LOSS = 0.02
    MAX_DRAWDOWN = 0.10

    HORIZONS = [15, 30, 60]

    def __init__(self, model_dir, mode="official", policy=None):

        if mode not in ["official", "demo"]:
            raise ValueError("Invalid risk mode")

        self.mode = mode
        self.policy = resolve_policy(mode, policy)

        self.model_dir = Path(model_dir)

        self.manifest = json.loads(
            (self.model_dir / "manifest.json").read_text()
        )

        if (
            self.manifest["ticker"] != "INTC"
            or self.manifest["version"] != "V5"
            or self.manifest["strategy"] != "cash"
        ):
            raise ValueError("Invalid frozen configuration")

        self.model_run_id = self.model_dir.name

    # 1. Input validation

    @staticmethod
    def validate_number(value, name):

        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
        ):
            raise ValueError(f"Invalid {name}")

        return float(value)

    @staticmethod
    def utc_timestamp(value):

        timestamp = pd.Timestamp(value)

        if pd.isna(timestamp) or timestamp.tzinfo is None:
            raise ValueError("Timezone-aware timestamp required")

        return timestamp.tz_convert("UTC")

    # 2. Standard rejection response

    def reject(self, reason, error=None):

        return {
            "status": "REJECTED",
            "reason": reason,
            "ticker": "INTC",
            "portfolio_scope": self.mode,
            "quantity": 0,
            "error": error
        }

    # 3. Validate the strategy decision

    def validate_decision(self, decision, entry_time):

        if decision["ticker"] != "INTC":
            raise ValueError("Ticker mismatch")

        if decision["model_version"] != "V5":
            raise ValueError("Version mismatch")

        if decision["model_run_id"] != self.model_run_id:
            raise ValueError("Model run mismatch")

        if decision["mode"] != self.mode:
            raise ValueError("Mode mismatch")

        if decision["portfolio_scope"] != self.mode:
            raise ValueError("Portfolio scope mismatch")

        if decision["policy"] != self.policy:
            raise ValueError("Unexpected policy")

        horizon = decision["horizon_min"]

        if type(horizon) is not int or horizon not in self.HORIZONS:
            raise ValueError("Invalid horizon")

        probability = self.validate_number(
            decision["profit_probability"],
            "probability"
        )

        predicted_return = self.validate_number(
            decision["predicted_net_return"],
            "predicted return"
        )

        if not 0.0 <= probability <= 1.0:
            raise ValueError("Invalid probability")

        if self.policy == RANKED:
            if horizon != RANKED_HORIZON:
                raise ValueError("Ranked policy requires 60-minute horizon")
            if probability < RANKED_THRESHOLD:
                raise ValueError("Ranked score below frozen threshold")
            if decision.get("reason") != "RANKED_FIXED_OPPORTUNITY":
                raise ValueError("Invalid ranked policy reason")
        elif self.policy != ACTIVE:

            if probability < 0.40:
                raise ValueError("Probability threshold not satisfied")

            if predicted_return <= 0:
                raise ValueError("Non-positive predicted return")

        signal = self.utc_timestamp(
            decision["signal_time"]
        )

        if self.policy == ACTIVE:

            if (
                decision.get("reason") != "ACTIVE_EXPOSURE_FIRST_SIGNAL"
                or not is_active_signal(signal)
            ):
                raise ValueError("Invalid active policy signal")

        if self.policy == DELAYED and not is_delayed_signal(signal):
            raise ValueError("Invalid delayed signal")

        if self.policy == RANKED and not is_ranked_signal(signal):
            raise ValueError("Invalid ranked signal")

        if entry_time != signal + pd.Timedelta(minutes=1):
            raise ValueError("Unexpected entry timestamp")

        session = signal.tz_convert(
            "America/New_York"
        ).date()

        if decision["session"] != session.isoformat():
            raise ValueError("Session mismatch")

        market_open, market_close, _ = (
            get_market_hours(session)
        )

        if (
            signal < market_open + pd.Timedelta(minutes=5)
            or signal + pd.Timedelta(minutes=60) > market_close
            or (signal - market_open) % pd.Timedelta(minutes=5)
            != pd.Timedelta(0)
        ):
            raise ValueError("Signal outside admissible market hours")

        planned_exit = signal + pd.Timedelta(
            minutes=horizon
        )

        return signal, session, planned_exit

    # 4. Validate portfolio snapshot

    def validate_portfolio(self, portfolio, entry_time, session):

        if portfolio["portfolio_scope"] != self.mode:
            raise ValueError("Portfolio scope mismatch")

        if portfolio["session"] != session.isoformat():
            raise ValueError("Portfolio session mismatch")

        if self.utc_timestamp(portfolio["as_of"]) != entry_time:
            raise ValueError("Stale portfolio snapshot")

        values = {}

        for name in [
            "cash",
            "equity",
            "day_start_equity",
            "peak_equity"
        ]:

            values[name] = self.validate_number(
                portfolio[name], name
            )

        if (
            values["cash"] < 0
            or values["equity"] <= 0
            or values["day_start_equity"] <= 0
            or values["peak_equity"] < values["equity"]
            or values["peak_equity"] < values["day_start_equity"]
        ):
            raise ValueError("Invalid portfolio balances")

        for name in [
            "has_open_position",
            "has_pending_order"
        ]:

            if type(portfolio[name]) is not bool:
                raise ValueError(f"Invalid {name}")

        return values

    # 5. Main risk assessment

    def assess(
        self,
        decision,
        *,
        portfolio,
        entry_time,
        entry_price
    ):

        # Never authorize an official BUY

        if self.policy == CASH:

            return self.reject(
                "FROZEN_CASH_POLICY"
            )

        try:

            if decision["action"] != "BUY":

                return self.reject("NOT_BUY_SIGNAL")

            entry_time = self.utc_timestamp(entry_time)

            signal, session, planned_exit = (
                self.validate_decision(
                    decision,
                    entry_time
                )
            )

            values = self.validate_portfolio(
                portfolio,
                entry_time,
                session
            )

            price = self.validate_number(
                entry_price,
                "entry price"
            )

            if price <= 0:
                raise ValueError("Invalid entry price")

        except (
            ValueError,
            KeyError,
            TypeError,
            OverflowError
        ) as error:

            return self.reject(
                "INVALID_INPUT",
                str(error)
            )

        # 6. Prevent concurrent positions

        if portfolio["has_open_position"]:

            return self.reject(
                "POSITION_ALREADY_OPEN"
            )

        if portfolio["has_pending_order"]:

            return self.reject(
                "PENDING_ORDER_EXISTS"
            )

        cash = values["cash"]

        equity = values["equity"]

        # In this system, a flat portfolio holds only cash

        if not math.isclose(
            cash,
            equity,
            rel_tol=1e-9,
            abs_tol=1e-6
        ):
            return self.reject(
                "INCONSISTENT_FLAT_PORTFOLIO"
            )

        # 7. Daily loss and drawdown controls

        daily_loss = (
            1 - equity / values["day_start_equity"]
        )

        drawdown = (
            1 - equity / values["peak_equity"]
        )

        if equity <= (
            values["day_start_equity"]
            * (1 - self.MAX_DAILY_LOSS)
        ):
            return self.reject(
                "DAILY_LOSS_LIMIT"
            )

        if equity <= (
            values["peak_equity"]
            * (1 - self.MAX_DRAWDOWN)
        ):
            return self.reject(
                "DRAWDOWN_LIMIT"
            )

        # 8. Estimate execution costs

        buy_fill = price * (1 + self.SLIPPAGE)

        entry_cost = buy_fill * (1 + self.FEE)

        stop_price = buy_fill * (1 - self.STOP_LOSS)

        stop_sell_fill = (
            stop_price * (1 - self.SLIPPAGE)
        )

        stop_proceeds = (
            stop_sell_fill * (1 - self.FEE)
        )

        planned_loss_per_share = (
            entry_cost - stop_proceeds
        )

        if (
            not math.isfinite(entry_cost)
            or not math.isfinite(planned_loss_per_share)
            or entry_cost <= 0
            or planned_loss_per_share <= 0
        ):
            return self.reject(
                "INVALID_EXECUTION_ESTIMATE"
            )

        # 9. Calculate position size

        allocation_budget = (
            equity * self.MAX_ALLOCATION
        )

        risk_budget = (
            equity * self.RISK_PER_TRADE
        )

        quantity_by_allocation = math.floor(
            allocation_budget / entry_cost
        )

        quantity_by_risk = math.floor(
            risk_budget / planned_loss_per_share
        )

        quantity_by_cash = math.floor(
            cash / entry_cost
        )

        quantity = min(
            quantity_by_allocation,
            quantity_by_risk,
            quantity_by_cash
        )

        if quantity <= 0:

            return self.reject(
                "INSUFFICIENT_CAPITAL"
            )

        estimated_cost = quantity * entry_cost

        planned_risk = (
            quantity * planned_loss_per_share
        )

        # Final safety checks

        if (
            estimated_cost > cash
            or estimated_cost > allocation_budget
            or planned_risk > risk_budget
        ):
            return self.reject(
                "POSITION_SIZE_LIMIT"
            )

        # 10. Return an approved risk plan
        # Does not modify the portfolio

        return {

            "status": "APPROVED",

            "reason": "RISK_CHECKS_PASSED",

            "ticker": "INTC",

            "model_version": "V5",

            "model_run_id": self.model_run_id,

            "portfolio_scope": self.mode,

            "session": session.isoformat(),

            "signal_time": signal.isoformat(),

            "entry_time": entry_time.isoformat(),

            "planned_exit_time": planned_exit.isoformat(),

            "horizon_min": decision["horizon_min"],

            "quantity": quantity,

            "entry_price": price,

            "buy_fill": buy_fill,

            "entry_cost_per_share": entry_cost,

            "estimated_entry_cost": estimated_cost,

            "stop_price": stop_price,

            "planned_loss_per_share": planned_loss_per_share,

            "planned_risk": planned_risk,

            "risk_budget": risk_budget,

            "allocation_budget": allocation_budget,

            "allocation_fraction": estimated_cost / equity,

            "risk_fraction": planned_risk / equity,

            "daily_loss_fraction": daily_loss,

            "drawdown_fraction": drawdown,

            "fee": self.FEE,

            "slippage": self.SLIPPAGE
        }
