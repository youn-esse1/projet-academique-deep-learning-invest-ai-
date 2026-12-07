
# ============================================================
# INVEST AI V4 - RISK MANAGEMENT AGENT
# ============================================================

# 1. IMPORTS

import math


# ============================================================
# 2. RISK AGENT
# ============================================================

class RiskV4Agent:

    def __init__(
        self,
        max_allocation=0.20,
        max_risk_per_trade=0.005,
        stop_loss_pct=0.015,
        daily_loss_limit=0.02,
        max_drawdown=0.10,
        fee_rate=0.001,
        slippage_rate=0.0005
    ):

        for name, value in {
            "max_allocation": max_allocation,
            "max_risk_per_trade": max_risk_per_trade,
            "stop_loss_pct": stop_loss_pct,
            "daily_loss_limit": daily_loss_limit,
            "max_drawdown": max_drawdown,
        }.items():

            if not 0 < value < 1:
                raise ValueError(
                    f"Invalid risk setting: {name}"
                )

        if not 0 <= fee_rate < 1:
            raise ValueError("Invalid fee rate")

        if not 0 <= slippage_rate < 1:
            raise ValueError("Invalid slippage rate")

        self.max_allocation = max_allocation

        self.max_risk_per_trade = max_risk_per_trade

        self.stop_loss_pct = stop_loss_pct

        self.daily_loss_limit = daily_loss_limit

        self.max_drawdown = max_drawdown

        self.fee_rate = fee_rate

        self.slippage_rate = slippage_rate


    # ========================================================
    # 3. REJECT TRANSACTION
    # ========================================================

    def reject(self, reason):

        return {
            "agent": "Risk Agent V4",
            "approved": False,
            "action": "HOLD",
            "quantity": 0,
            "reason": reason
        }


    # ========================================================
    # 4. EVALUATE STRATEGY DECISION
    # ========================================================

    def evaluate(
        self,
        decision,
        *,
        cash,
        equity,
        peak_equity,
        session_start_equity,
        reference_price=None,
        position_quantity=0
    ):

        """
        cash:
            Available virtual cash.

        equity:
            Current marked-to-market portfolio value.

        peak_equity:
            Highest recorded portfolio equity.

        session_start_equity:
            Equity at the start of today's session.

        reference_price:
            Expected entry price for BUY.

        position_quantity:
            Currently held INTC shares.
        """

        # ----------------------------------------------------
        # VALIDATE PORTFOLIO STATE
        # ----------------------------------------------------

        values = (
            cash,
            equity,
            peak_equity,
            session_start_equity
        )

        if any(
            not math.isfinite(float(v))
            for v in values
        ):
            raise ValueError(
                "Invalid portfolio values"
            )

        if (
            cash < 0
            or equity <= 0
            or peak_equity <= 0
            or session_start_equity <= 0
        ):
            raise ValueError(
                "Invalid portfolio state"
            )

        if peak_equity < equity - 1e-6:
            raise ValueError(
                "Peak equity cannot be below equity"
            )

        if (
            not isinstance(position_quantity, int)
            or position_quantity < 0
        ):
            raise ValueError(
                "Invalid position quantity"
            )

        action = decision.get("action")

        # ----------------------------------------------------
        # CASE 1: HOLD
        # ----------------------------------------------------

        if action == "HOLD":
            return self.reject(
                "Strategy requested HOLD"
            )

        # ----------------------------------------------------
        # CASE 2: SELL
        # Risk limits must not block a required exit.
        # ----------------------------------------------------

        if action == "SELL":

            if position_quantity == 0:
                return self.reject(
                    "No position to sell"
                )

            return {
                "agent": "Risk Agent V4",
                "approved": True,
                "action": "SELL",
                "quantity": position_quantity,
                "reason": "Closing existing position"
            }

        if action != "BUY":
            raise ValueError(
                f"Unknown action: {action}"
            )

        # ----------------------------------------------------
        # CASE 3: EXISTING POSITION
        # ----------------------------------------------------

        if position_quantity > 0:
            return self.reject(
                "An INTC position is already open"
            )

        # ----------------------------------------------------
        # CASE 4: DAILY LOSS LIMIT
        # ----------------------------------------------------

        daily_loss = max(
            0.0,
            (
                session_start_equity - equity
            ) / session_start_equity
        )

        if daily_loss >= self.daily_loss_limit:

            return self.reject(
                "Daily loss limit reached"
            )

        # ----------------------------------------------------
        # CASE 5: MAXIMUM DRAWDOWN
        # ----------------------------------------------------

        drawdown = max(
            0.0,
            (peak_equity - equity)
            / peak_equity
        )

        if drawdown >= self.max_drawdown:

            return self.reject(
                "Maximum drawdown limit reached"
            )

        # ----------------------------------------------------
        # CASE 6: REFERENCE PRICE
        # ----------------------------------------------------

        if reference_price is None:
            raise ValueError(
                "BUY requires a reference price"
            )

        reference_price = float(reference_price)

        if (
            not math.isfinite(reference_price)
            or reference_price <= 0
        ):
            raise ValueError(
                "Invalid reference price"
            )

        # ----------------------------------------------------
        # CASE 7: ESTIMATED EXECUTION PRICE
        # ----------------------------------------------------

        buy_price = reference_price * (
            1 + self.slippage_rate
        )

        entry_cost_per_share = buy_price * (
            1 + self.fee_rate
        )

        # Indicative stop-loss level
        stop_price = reference_price * (
            1 - self.stop_loss_pct
        )

        stop_sell_price = stop_price * (
            1 - self.slippage_rate
        )

        stop_proceeds_per_share = stop_sell_price * (
            1 - self.fee_rate
        )

        # Include fees and assumed slippage
        risk_per_share = (
            entry_cost_per_share
            - stop_proceeds_per_share
        )

        if risk_per_share <= 0:
            raise ValueError(
                "Invalid stop-loss risk estimate"
            )

        # ----------------------------------------------------
        # CASE 8: POSITION SIZING
        # ----------------------------------------------------

        # Keep the 20% cash-allocation rule used
        # in our previous experimental backtests.
        allocation_budget = (
            min(cash, equity)
            * self.max_allocation
        )

        quantity_by_allocation = int(
            allocation_budget
            / entry_cost_per_share
        )

        # Additional limit based on estimated
        # loss if stop-loss is executed as assumed.
        max_risk_usd = (
            equity * self.max_risk_per_trade
        )

        quantity_by_risk = int(
            max_risk_usd
            / risk_per_share
        )

        quantity = min(
            quantity_by_allocation,
            quantity_by_risk
        )

        if quantity <= 0:
            return self.reject(
                "Insufficient capital or risk budget"
            )

        estimated_entry_cost = (
            quantity * entry_cost_per_share
        )

        estimated_stop_loss = (
            quantity * risk_per_share
        )

        # ----------------------------------------------------
        # CASE 9: APPROVE BUY
        # ----------------------------------------------------

        return {
            "agent": "Risk Agent V4",
            "approved": True,
            "action": "BUY",
            "quantity": quantity,
            "reference_price": reference_price,
            "estimated_buy_price": buy_price,
            "stop_loss_price": stop_price,
            "estimated_entry_cost": (
                estimated_entry_cost
            ),
            "estimated_stop_loss_usd": (
                estimated_stop_loss
            ),
            "max_risk_usd": max_risk_usd,
            "reason": "Risk checks passed"
        }
