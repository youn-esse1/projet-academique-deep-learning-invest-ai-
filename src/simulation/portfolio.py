"""Virtual cash, shares and average fill price for a long-only paper portfolio."""
from dataclasses import dataclass


@dataclass
class Portfolio:
    cash: float
    shares: int = 0
    avg_entry_price: float | None = None

    def equity(self, mark_price: float) -> float:
        return self.cash + self.shares * mark_price

    def execute(self, side, quantity, open_price, fee_bps=10.0, slippage_bps=5.0):
        """Execute at a specified reference price (open or triggered stop).

        Applying adverse slippage at either price keeps costs consistent.
        """
        if side not in ('BUY', 'SELL'):
            raise ValueError('Unsupported side.')
        if quantity <= 0 or open_price <= 0:
            raise ValueError('Quantity and price must be positive.')
        fee_rate = fee_bps / 10_000.0
        slip_rate = slippage_bps / 10_000.0
        fill_price = open_price * (1 + slip_rate if side == 'BUY' else 1 - slip_rate)
        notional = quantity * fill_price
        fee = notional * fee_rate

        if side == 'BUY':
            if notional + fee > self.cash + 1e-6:
                raise ValueError('Insufficient cash.')
            old_cost_basis = self.shares * (self.avg_entry_price or 0.0)
            new_shares = self.shares + quantity
            self.avg_entry_price = (old_cost_basis + notional) / new_shares
            self.cash -= notional + fee
            self.shares = new_shares
        else:
            if quantity > self.shares:
                raise ValueError('Cannot sell shares not held.')
            self.cash += notional - fee
            self.shares -= quantity
            if self.shares == 0:
                self.avg_entry_price = None

        return {
            'action': side,
            'quantity': int(quantity),
            'fill_price': float(fill_price),
            'notional': float(notional),
            'fee': float(fee),
        }
