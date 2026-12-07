"""Paper execution: no access to a real brokerage account."""


class ExecutionAgent:
    def __init__(self, fee_bps, slippage_bps):
        self.fee_bps = fee_bps
        self.slippage_bps = slippage_bps

    def execute(self, portfolio, action, quantity, open_price):
        if quantity <= 0 or action == 'HOLD':
            return None
        return portfolio.execute(
            action, quantity, open_price,
            fee_bps=self.fee_bps,
            slippage_bps=self.slippage_bps,
        )
