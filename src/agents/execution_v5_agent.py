
import math

import pandas as pd

from src.agents.trading_policy_v5 import ACTIVE, CASH, resolve_policy

from src.agents.risk_v5_agent import RiskV5Agent

from src.agents.prediction_v5_agent import get_market_hours


class ExecutionV5Agent:

    def __init__(self, model_dir, mode="official", policy=None):

        self.policy = resolve_policy(mode, policy)

        self.risk = RiskV5Agent(
            model_dir,
            mode=mode,
            policy=self.policy
        )

        self.mode = mode

        self.initial_capital = float(
            self.risk.manifest["initial_capital"]
        )

        self.cash = self.initial_capital

        self.position = None

        self.trades = []

        self.realized_pnl = 0.0

        self.peak_equity = self.initial_capital

        self.day_start_equity = self.initial_capital

        self.max_drawdown = 0.0

        self.session = None

        self.market_close = None

        self.as_of = None

        self.mark_price = None

        self.current_bar = None

    # 1. Validate market price

    def validate_price(self, value):

        value = self.risk.validate_number(
            value, "market price"
        )

        if value <= 0:
            raise ValueError("Invalid market price")

        return value

    # 2. Portfolio valuation

    def equity(self):

        if self.position is None:
            return self.cash

        quantity = self.position["quantity"]

        # Estimated net liquidation value

        liquidation_price = (
            self.mark_price
            * (1 - self.risk.SLIPPAGE)
            * (1 - self.risk.FEE)
        )

        return self.cash + quantity * liquidation_price

    def update_drawdown(self):

        equity = self.equity()

        self.peak_equity = max(
            self.peak_equity,
            equity
        )

        drawdown = 1 - equity / self.peak_equity

        self.max_drawdown = max(
            self.max_drawdown,
            drawdown
        )

    # 3. Portfolio snapshot for Risk Agent

    def snapshot(self):

        if self.as_of is None:
            raise ValueError("Portfolio clock not initialized")

        return {

            "portfolio_scope": self.mode,

            "session": self.session.isoformat(),

            "as_of": self.as_of.isoformat(),

            "cash": self.cash,

            "equity": self.equity(),

            "day_start_equity": self.day_start_equity,

            "peak_equity": self.peak_equity,

            "max_drawdown": self.max_drawdown,

            "realized_pnl": self.realized_pnl,

            "has_open_position": self.position is not None,

            "has_pending_order": False,

            "number_of_trades": len(self.trades),

            "position": (
                dict(self.position)
                if self.position is not None
                else None
            )
        }

    # 4. Receive the opening price of a new minute

    def open_minute(self, timestamp, opening_price):

        timestamp = self.risk.utc_timestamp(timestamp)

        price = self.validate_price(opening_price)

        if self.current_bar is not None:
            raise ValueError("Previous minute not closed")

        if timestamp != timestamp.floor("min"):
            raise ValueError("Invalid minute timestamp")

        session = timestamp.tz_convert(
            "America/New_York"
        ).date()

        market_open, market_close, previous_session = (
            get_market_hours(session)
        )

        if not market_open <= timestamp < market_close:
            raise ValueError("Outside market hours")

        if self.session == session:

            if timestamp != self.as_of:
                raise ValueError("Missing or duplicate minute")

        elif self.session is not None:

            if self.position is not None:
                raise ValueError("Unexpected overnight position")

            if self.as_of != self.market_close:
                raise ValueError("Previous session incomplete")

            if self.session != previous_session:
                raise ValueError("Missing trading session")

        # Initialize a new trading session

        if self.session != session:

            self.session = session

            self.market_close = market_close

            self.day_start_equity = self.cash

        self.as_of = timestamp

        self.mark_price = price

        self.current_bar = {
            "timestamp": timestamp,
            "open": price
        }

        self.update_drawdown()

        return self.snapshot()

    # 5. Execute an approved BUY

    def execute_entry(self, decision, risk_plan):

        if self.policy == CASH:

            return {
                "status": "REJECTED",
                "reason": "FROZEN_CASH_POLICY"
            }

        if self.current_bar is None:

            return {
                "status": "REJECTED",
                "reason": "NO_ACTIVE_MARKET_BAR"
            }

        if self.position is not None:

            return {
                "status": "REJECTED",
                "reason": "POSITION_ALREADY_OPEN"
            }

        # Reassess the order using the current state.
        # Never trust a previously approved plan blindly.

        verified = self.risk.assess(

            decision,

            portfolio=self.snapshot(),

            entry_time=self.current_bar["timestamp"],

            entry_price=self.current_bar["open"]
        )

        if verified["status"] != "APPROVED":
            return verified

        if not isinstance(risk_plan, dict) or risk_plan != verified:

            return {
                "status": "REJECTED",
                "reason": "RISK_PLAN_MISMATCH"
            }

        quantity = verified["quantity"]

        cost = verified["estimated_entry_cost"]

        if cost > self.cash:

            return {
                "status": "REJECTED",
                "reason": "INSUFFICIENT_CASH"
            }

        trade_id = (
            f"official-{self.session.isoformat()}-{len(self.trades) + 1:06d}"
            if self.policy == ACTIVE
            else f"{self.mode}-{len(self.trades) + 1:06d}"
        )

        self.position = {

            "trade_id": trade_id,

            "ticker": "INTC",

            "quantity": quantity,

            "signal_time": verified["signal_time"],

            "entry_time": verified["entry_time"],

            "horizon_min": verified["horizon_min"],

            "entry_price": verified["entry_price"],

            "buy_fill": verified["buy_fill"],

            "entry_cost": cost,

            "stop_price": verified["stop_price"],

            "planned_exit_time": verified["planned_exit_time"],

            "planned_risk": verified["planned_risk"]
        }

        self.cash -= cost

        self.update_drawdown()

        return {

            "status": "FILLED",

            "event_type": "BUY_FILLED",

            "portfolio_scope": self.mode,

            **self.position,

            "cash_after": self.cash,

            "equity_after": self.equity()
        }

    # 6. Close a position

    def _execute_exit(self, raw_price, observed_at, reason):

        position = self.position

        quantity = position["quantity"]

        sell_fill = raw_price * (
            1 - self.risk.SLIPPAGE
        )

        sell_value = quantity * sell_fill

        sell_fee = sell_value * self.risk.FEE

        proceeds = sell_value - sell_fee

        pnl = proceeds - position["entry_cost"]

        gross_pnl = quantity * (
            raw_price - position["entry_price"]
        )

        buy_fee = (
            quantity
            * position["buy_fill"]
            * self.risk.FEE
        )

        slippage_cost = quantity * (

            position["buy_fill"] - position["entry_price"]

            + raw_price - sell_fill
        )

        total_costs = buy_fee + sell_fee + slippage_cost

        assert math.isclose(
            gross_pnl - total_costs,
            pnl,
            abs_tol=1e-6
        )

        self.cash += proceeds

        self.realized_pnl += pnl

        self.position = None

        self.update_drawdown()

        trade = {

            **position,

            "status": "FILLED",

            "event_type": "SELL_FILLED",

            "portfolio_scope": self.mode,

            "exit_reason": reason,

            "observed_at": observed_at.isoformat(),

            "exit_price": raw_price,

            "sell_fill": sell_fill,

            "exit_proceeds": proceeds,

            "gross_pnl": gross_pnl,

            "total_costs": total_costs,

            "net_pnl": pnl,

            "net_return": pnl / position["entry_cost"],

            "cash_after": self.cash,

            "equity_after": self.equity()
        }

        self.trades.append(trade)

        assert math.isclose(

            self.cash,

            self.initial_capital + self.realized_pnl,

            abs_tol=1e-6
        )

        return dict(trade)

    # 7. Receive completed minute data

    def close_minute(
        self,
        timestamp,
        high,
        low,
        close
    ):

        timestamp = self.risk.utc_timestamp(timestamp)

        if self.current_bar is None:
            raise ValueError("No minute to close")

        if timestamp != self.current_bar["timestamp"]:
            raise ValueError("Minute timestamp mismatch")

        opening = self.current_bar["open"]

        high = self.validate_price(high)
        low = self.validate_price(low)
        close = self.validate_price(close)

        if (
            high < max(opening, close)
            or low > min(opening, close)
            or high < low
        ):
            raise ValueError("Invalid OHLC data")

        observed_at = timestamp + pd.Timedelta(minutes=1)

        exit_price = None
        reason = None

        if self.position is not None:

            stop_price = self.position["stop_price"]

            planned_exit = pd.Timestamp(
                self.position["planned_exit_time"]
            )

            # Priority 1: opening gap below the stop

            if opening <= stop_price:

                exit_price = opening

                reason = "STOP_GAP"

            # Priority 2: intraminute stop

            elif low <= stop_price:

                exit_price = stop_price

                reason = "STOP_LOSS"

            # Priority 3: planned time exit

            elif observed_at >= planned_exit:

                exit_price = close

                reason = "TIME_EXIT"

            if observed_at >= self.market_close and reason is None:

                raise ValueError("Position exceeds market close")

        # Move simulation clock to minute close

        self.as_of = observed_at

        self.current_bar = None

        self.mark_price = close

        if reason is not None:

            return self._execute_exit(
                exit_price,
                observed_at,
                reason
            )

        self.update_drawdown()

        return None

    # 8. Performance report

    def report(self):

        equity = self.equity()

        profitable_trades = sum(

            trade["net_pnl"] > 0

            for trade in self.trades
        )

        return {

            "portfolio_scope": self.mode,

            "initial_capital": self.initial_capital,

            "cash": self.cash,

            "equity": equity,

            "realized_pnl": self.realized_pnl,

            "total_pnl": equity - self.initial_capital,

            "return_pct": (
                equity / self.initial_capital - 1
            ) * 100,

            "max_drawdown_pct": self.max_drawdown * 100,

            "trades": len(self.trades),

            "win_rate": (

                profitable_trades / len(self.trades)

                if self.trades else None
            ),

            "total_transaction_costs": sum(

                trade["total_costs"]

                for trade in self.trades
            )
        }
