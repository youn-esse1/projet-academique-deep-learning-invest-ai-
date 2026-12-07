"""Long-only sizing with a 5%-by-default protective stop below average entry.

This is a research simulation, not a broker order-management system.
"""


class RiskAgent:
    def __init__(self, max_allocation, fee_bps, slippage_bps, stop_loss_pct=0.05):
        if not 0 < max_allocation <= 1:
            raise ValueError('max_allocation must be in (0, 1].')
        if not 0 < stop_loss_pct < 1:
            raise ValueError('stop_loss_pct must be in (0, 1).')
        self.max_allocation = float(max_allocation)
        self.fee_rate = float(fee_bps) / 10_000.0
        self.slippage_rate = float(slippage_bps) / 10_000.0
        self.stop_loss_pct = float(stop_loss_pct)

    def size_order(self, action, portfolio, open_price):
        if open_price <= 0:
            raise ValueError('Execution price must be positive.')
        if action == 'SELL':
            return portfolio.shares
        if action != 'BUY':
            return 0

        # Size at the next market open; account for fees and adverse slippage.
        fill = open_price * (1.0 + self.slippage_rate)
        unit_cost = fill * (1.0 + self.fee_rate)
        equity_at_open = portfolio.equity(open_price)
        max_new_notional = max(
            0.0,
            self.max_allocation * equity_at_open - portfolio.shares * open_price,
        )
        return max(0, min(
            int(portfolio.cash // unit_cost),
            int(max_new_notional // unit_cost),
        ))

    def stop_price(self, portfolio):
        """Fixed percentage below weighted average fill of all held shares.

        Stops are recalculated only after an actual buy/sell changes holdings.
        This is NOT a trailing stop, and it does not guarantee the fill price.
        """
        if portfolio.shares <= 0 or portfolio.avg_entry_price is None:
            return None
        return float(portfolio.avg_entry_price * (1.0 - self.stop_loss_pct))
