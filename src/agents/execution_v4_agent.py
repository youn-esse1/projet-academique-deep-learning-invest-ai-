
# ============================================================
# INVEST AI V4 - EXECUTION AGENT
# Virtual trading, portfolio and stop-loss management
# ============================================================

import math
import pandas as pd


class ExecutionV4Agent:

    def __init__(
        self,
        initial_capital=1_000_000.0,
        fee_rate=0.001,
        slippage_rate=0.0005
    ):

        if not math.isfinite(initial_capital) or initial_capital <= 0:
            raise ValueError("Invalid initial capital")

        if not 0 <= fee_rate < 1 or not 0 <= slippage_rate < 1:
            raise ValueError("Invalid execution costs")

        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)

        self.fee_rate = float(fee_rate)
        self.slippage_rate = float(slippage_rate)

        self.position = None
        self.trades = []

        self.realized_pnl = 0.0
        self.peak_equity = float(initial_capital)

        self.last_price = None
        self._last_bar_time = None

    # ========================================================
    # 1. VALIDATE VALUES
    # ========================================================

    @staticmethod
    def _timestamp(value):

        ts = pd.Timestamp(value)

        if ts.tzinfo is None:
            raise ValueError(
                "Timestamps must include timezone"
            )

        return ts.tz_convert("UTC")

    @staticmethod
    def _positive_price(value, field):

        price = float(value)

        if not math.isfinite(price) or price <= 0:
            raise ValueError(f"Invalid {field}")

        return price

    # ========================================================
    # 2. PORTFOLIO SNAPSHOT
    # ========================================================

    def snapshot(self):

        qty = (
            self.position["quantity"]
            if self.position else 0
        )

        if qty and self.last_price is None:
            raise RuntimeError(
                "Missing mark-to-market price"
            )

        equity = (
            self.cash
            + qty * (self.last_price or 0.0)
        )

        self.peak_equity = max(
            self.peak_equity, equity
        )

        return {
            "cash": float(self.cash),
            "equity": float(equity),
            "peak_equity": float(self.peak_equity),
            "drawdown_pct": float(
                (equity / self.peak_equity - 1) * 100
            ),
            "position_quantity": qty,
            "position_open": bool(qty),
            "realized_pnl": float(self.realized_pnl),
            "completed_trades": len(self.trades),
        }

    # ========================================================
    # 3. EXECUTE BUY
    # ========================================================

    def buy(
        self,
        risk_result,
        raw_open,
        entry_time,
        horizon_minutes=15
    ):

        if self.position is not None:
            raise ValueError(
                "A position is already open"
            )

        if (
            not risk_result.get("approved")
            or risk_result.get("action") != "BUY"
        ):
            raise ValueError(
                "BUY requires Risk Agent approval"
            )

        qty = risk_result.get("quantity")

        if (
            isinstance(qty, bool)
            or not isinstance(qty, int)
            or qty <= 0
        ):
            raise ValueError(
                "Invalid approved quantity"
            )

        if (
            not isinstance(horizon_minutes, int)
            or horizon_minutes <= 0
        ):
            raise ValueError("Invalid horizon")

        time = self._timestamp(entry_time)

        raw_open = self._positive_price(
            raw_open, "entry price"
        )

        reference = self._positive_price(
            risk_result["reference_price"],
            "risk reference"
        )

        stop = self._positive_price(
            risk_result["stop_loss_price"],
            "stop price"
        )

        # Risk approval must match execution price.
        # Otherwise, recompute risk before buying.
        if not math.isclose(
            raw_open,
            reference,
            rel_tol=1e-8,
            abs_tol=1e-8
        ):
            raise ValueError(
                "Entry price changed; re-evaluate risk"
            )

        if stop >= raw_open:
            raise ValueError(
                "Stop must be below entry"
            )

        # Apply slippage and entry fee
        executed_buy = raw_open * (
            1 + self.slippage_rate
        )

        total_debit = (
            qty * executed_buy
            * (1 + self.fee_rate)
        )

        if total_debit > self.cash + 1e-7:
            raise ValueError(
                "Insufficient cash"
            )

        # Update portfolio
        self.cash -= total_debit
        self._last_bar_time = None

        self.position = {
            "quantity": qty,
            "entry_time": time,
            "planned_exit_time": (
                time + pd.Timedelta(
                    minutes=horizon_minutes
                )
            ),
            "raw_entry": raw_open,
            "buy_price": executed_buy,
            "buy_debit": total_debit,
            "stop_price": stop,
        }

        self.last_price = raw_open

        self.snapshot()

        return {
            "event": "BUY",
            "time": time.isoformat(),
            "quantity": qty,
            "executed_price": float(executed_buy),
            "cash_after": float(self.cash),
            "stop_price": float(stop),
            "planned_exit_time": (
                self.position[
                    "planned_exit_time"
                ].isoformat()
            ),
        }

    # ========================================================
    # 4. CLOSE AN EXISTING POSITION
    # ========================================================

    def _close(
        self,
        raw_sell,
        exit_time,
        reason
    ):

        if self.position is None:
            raise ValueError(
                "No position to close"
            )

        time = self._timestamp(exit_time)
        position = self.position

        if time < position["entry_time"]:
            raise ValueError(
                "Exit before entry"
            )

        raw_sell = self._positive_price(
            raw_sell, "exit price"
        )

        qty = position["quantity"]

        sell_price = raw_sell * (
            1 - self.slippage_rate
        )

        proceeds = (
            qty * sell_price
            * (1 - self.fee_rate)
        )

        net_pnl = (
            proceeds - position["buy_debit"]
        )

        gross_pnl = (
            qty * (
                raw_sell - position["raw_entry"]
            )
        )

        # Update portfolio
        self.cash += proceeds
        self.realized_pnl += net_pnl

        trade = {
            "entry_time": (
                position["entry_time"].isoformat()
            ),
            "exit_time": time.isoformat(),
            "reason": reason,
            "quantity": qty,
            "entry_open": position["raw_entry"],
            "exit_raw_price": raw_sell,
            "buy_price": position["buy_price"],
            "sell_price": sell_price,
            "gross_pnl": gross_pnl,
            "trading_costs": gross_pnl - net_pnl,
            "net_pnl": net_pnl,
            "equity_after_trade": float(self.cash),
        }

        self.trades.append(trade)

        self.position = None
        self.last_price = None

        self.snapshot()

        return trade

    # ========================================================
    # 5. MANUAL / STRATEGY-APPROVED SELL
    # ========================================================

    def sell_approved(
        self,
        risk_result,
        raw_price,
        exit_time
    ):

        if (
            not risk_result.get("approved")
            or risk_result.get("action") != "SELL"
        ):
            raise ValueError(
                "SELL requires Risk Agent approval"
            )

        if self.position is None:
            raise ValueError(
                "No position to sell"
            )

        if (
            risk_result.get("quantity")
            != self.position["quantity"]
        ):
            raise ValueError(
                "Approved SELL quantity does not match"
            )

        return self._close(
            raw_price,
            exit_time,
            "APPROVED_SELL"
        )

    # ========================================================
    # 6. PROCESS A COMPLETE 1-MINUTE CANDLE
    # ========================================================

    def process_bar(
        self,
        bar_time,
        open_price,
        high,
        low,
        close
    ):

        time = self._timestamp(bar_time)

        o = self._positive_price(
            open_price, "open"
        )
        h = self._positive_price(high, "high")
        l = self._positive_price(low, "low")
        c = self._positive_price(close, "close")

        if (
            h < max(o, c)
            or l > min(o, c)
            or l > h
        ):
            raise ValueError(
                "Invalid OHLC candle"
            )

        # Detect missing 1-minute bars
        if self._last_bar_time is not None:

            interval = (
                time - self._last_bar_time
            )

            if interval != pd.Timedelta(minutes=1):
                raise ValueError(
                    "Missing or out-of-order 1-minute bar"
                )

        self._last_bar_time = time

        if self.position is None:
            return None

        if time < self.position["entry_time"]:
            raise ValueError(
                "Market bar predates entry"
            )

        bar_end = (
            time + pd.Timedelta(minutes=1)
        )

        planned = self.position[
            "planned_exit_time"
        ]

        if time >= planned:
            raise ValueError(
                "Missing the scheduled exit bar"
            )

        if bar_end > planned:
            raise ValueError(
                "Unexpected exit alignment"
            )

        stop = self.position["stop_price"]

        # STOP-LOSS
        # If both stop and scheduled exit occur
        # inside the same minute, assume stop first.
        if l <= stop:

            # A gap below the stop means a worse fill.
            raw_sell = min(o, stop)

            exit_time = (
                time if o <= stop else bar_end
            )

            return self._close(
                raw_sell,
                exit_time,
                "STOP_LOSS"
            )

        # SCHEDULED EXIT
        if bar_end == planned:

            return self._close(
                c,
                bar_end,
                "TIME_EXIT"
            )

        # POSITION STILL OPEN
        self.last_price = c
        self.snapshot()

        return None
