"""Next-open replay plus protective stops using each session's Open and Low.

The signal is computed from past closes. A resting stop may fill later on the
same trading day; the Low is used ONLY to simulate that already-placed order.
OHLC cannot determine the exact intraday path, and stops are not guaranteed.
"""

import numpy as np
import pandas as pd

from src.agents.strategy_agent import StrategyAgent
from src.agents.risk_agent import RiskAgent
from src.agents.execution_agent import ExecutionAgent
from src.simulation.portfolio import Portfolio


def run_backtest(forecasts: pd.DataFrame, ledger, initial_capital, threshold,
                 max_allocation, fee_bps, slippage_bps, stop_loss_pct=0.05):
    if forecasts.empty:
        raise ValueError('No rows to simulate.')
    if 'low_price' not in forecasts.columns:
        raise ValueError('Stop-loss replay requires the session low_price.')
    forecasts = forecasts.sort_values('execution_date').reset_index(drop=True)
    if forecasts['execution_date'].duplicated().any():
        raise ValueError('Duplicate execution dates in forecasts.')

    portfolio = Portfolio(cash=float(initial_capital))
    strategy = StrategyAgent(threshold)
    risk = RiskAgent(max_allocation, fee_bps, slippage_bps, stop_loss_pct)
    execution = ExecutionAgent(fee_bps, slippage_bps)
    fee_rate = fee_bps / 10_000.0
    slip_rate = slippage_bps / 10_000.0

    # Benchmark buys at the first open with the same simulated execution costs.
    first_open = float(forecasts.iloc[0]['open_price'])
    bh_fill = first_open * (1 + slip_rate)
    bh_qty = int(initial_capital // (bh_fill * (1 + fee_rate)))
    bh_cash = initial_capital - bh_qty * bh_fill * (1 + fee_rate)

    equity_rows, trade_rows, signal_rows = [], [], []
    stop_loss_count = 0

    def record_trade(filled, date, reason):
        filled['execution_date'] = date
        filled['reason'] = reason
        trade_rows.append(filled)
        ledger.append('PAPER_TRADE', filled.copy())

    for row in forecasts.itertuples(index=False):
        date = str(row.execution_date)
        open_price = float(row.open_price)
        low_price = float(row.low_price)
        close_price = float(row.close_price)
        predicted = float(row.predicted_return)
        if not np.isfinite([open_price, low_price, close_price, predicted]).all():
            raise ValueError('Invalid execution quote or forecast.')
        if min(open_price, low_price, close_price) <= 0:
            raise ValueError('Prices must be strictly positive.')
        if low_price > min(open_price, close_price) + 1e-6:
            raise ValueError('Session Low cannot exceed Open or Close.')

        ledger.append('PREDICTION', {
            'signal_date': row.signal_date,
            'execution_date': date,
            'predicted_close_to_close_return': predicted,
        })
        decision = strategy.decide(predicted, portfolio.shares)
        ledger.append('STRATEGY_DECISION', {'date': date, 'action': decision})

        # 1. At the opening bell, a pre-existing stop takes precedence.
        stop_before_open = risk.stop_price(portfolio)
        gap_stop = stop_before_open is not None and open_price <= stop_before_open
        approved_action = 'SELL' if gap_stop else decision
        quantity = portfolio.shares if gap_stop else risk.size_order(
            decision, portfolio, open_price,
        )
        ledger.append('RISK_DECISION', {
            'date': date,
            'requested_action': decision,
            'approved_action': approved_action,
            'approved_shares': int(quantity),
            'stop_before_open': stop_before_open,
            'gap_stop_triggered': bool(gap_stop),
        })

        if gap_stop:
            ledger.append('STOP_LOSS_TRIGGERED', {
                'date': date,
                'kind': 'GAP_AT_OPEN',
                'stop_level': stop_before_open,
                'reference_fill_price': open_price,
            })
            stop_loss_count += 1

        opening_trade = execution.execute(
            portfolio, approved_action, quantity, open_price,
        )
        if opening_trade:
            record_trade(
                opening_trade, date,
                'STOP_LOSS_GAP' if gap_stop else 'STRATEGY',
            )
        else:
            ledger.append('NO_TRADE', {
                'date': date,
                'reason': 'HOLD or zero approved shares',
            })

        # 2. If shares remain after the open, the resting stop can trigger
        #    during the session. The Low is an outcome, not a model input.
        stop_after_open = risk.stop_price(portfolio)
        intraday_stop = (
            stop_after_open is not None and low_price <= stop_after_open
        )
        if intraday_stop:
            ledger.append('STOP_LOSS_TRIGGERED', {
                'date': date,
                'kind': 'INTRADAY_LOW',
                'stop_level': stop_after_open,
                'session_low': low_price,
                'reference_fill_price': stop_after_open,
            })
            stop_loss_count += 1
            stopped_trade = execution.execute(
                portfolio, 'SELL', portfolio.shares, stop_after_open,
            )
            record_trade(stopped_trade, date, 'STOP_LOSS_INTRADAY')

        equity = float(portfolio.equity(close_price))
        benchmark = float(bh_cash + bh_qty * close_price)
        equity_rows.append({
            'Date': date,
            'portfolio_equity': equity,
            'benchmark_equity': benchmark,
            'cash': float(portfolio.cash),
            'shares': int(portfolio.shares),
            'Close': close_price,
        })
        signal_rows.append({
            'Date': date,
            'signal_date': row.signal_date,
            'predicted_return': predicted,
            'actual_close_to_close_return': float(row.actual_close_to_close_return),
            'decision': decision,
            'risk_approved_action': approved_action,
            'approved_quantity': int(quantity),
            'stop_loss_triggered': bool(gap_stop or intraday_stop),
            'executed': bool(opening_trade or intraday_stop),
        })
        ledger.append('PORTFOLIO_MARK', {
            'date': date,
            'equity': equity,
            'cash': float(portfolio.cash),
            'shares': int(portfolio.shares),
        })

    equity_df = pd.DataFrame(equity_rows)
    trades_df = pd.DataFrame(trade_rows, columns=[
        'execution_date', 'action', 'quantity', 'fill_price', 'notional', 'fee',
        'reason',
    ])
    signals_df = pd.DataFrame(signal_rows)
    curve = equity_df['portfolio_equity']
    drawdown = curve / curve.cummax() - 1
    metrics = {
        'initial_capital': float(initial_capital),
        'final_portfolio_equity': float(curve.iloc[-1]),
        'total_return_pct': float((curve.iloc[-1] / initial_capital - 1) * 100),
        'buyhold_return_pct': float((equity_df['benchmark_equity'].iloc[-1] / initial_capital - 1) * 100),
        'max_drawdown_pct': float(drawdown.min() * 100),
        'trade_count': len(trades_df),
        'stop_loss_count': stop_loss_count,
        'stop_loss_pct': float(stop_loss_pct),
        'sessions': len(equity_df),
        'start': str(equity_df['Date'].iloc[0]),
        'end': str(equity_df['Date'].iloc[-1]),
    }
    return equity_df, trades_df, signals_df, metrics
