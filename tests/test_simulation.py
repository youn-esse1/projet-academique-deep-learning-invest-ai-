import pandas as pd
from src.blockchain.ledger import HashLedger
from src.simulation.backtest import run_backtest
from src.simulation.portfolio import Portfolio


def forecast(signal, date, predicted, open_price, low_price, close_price):
    return {
        'signal_date': signal, 'execution_date': date,
        'predicted_return': predicted,
        'actual_close_to_close_return': 0.01,
        'open_price': float(open_price), 'low_price': float(low_price),
        'close_price': float(close_price),
    }


def test_backtest_respects_next_open_and_cash():
    forecasts = pd.DataFrame([
        forecast('2026-10-02', '2026-10-05', 0.03, 100, 99, 101),
        forecast('2026-10-05', '2026-10-06', -0.03, 102, 100, 100),
    ])
    ledger = HashLedger()
    equity, trades, signals, metrics = run_backtest(
        forecasts, ledger, initial_capital=1000., threshold=.001,
        max_allocation=.5, fee_bps=10, slippage_bps=5,
    )
    assert list(signals['decision']) == ['BUY', 'SELL']
    assert list(trades['action']) == ['BUY', 'SELL']
    assert float(trades.iloc[0]['fill_price']) > 100.
    assert float(trades.iloc[1]['fill_price']) < 102.
    assert equity.iloc[-1]['shares'] == 0
    assert equity.iloc[-1]['cash'] >= 0
    assert ledger.verify()
    assert metrics['trade_count'] == 2
    assert metrics['stop_loss_count'] == 0


def test_intraday_stop_after_buy_at_open():
    # Buy at 100, 5% stop at 95; the session's low crosses 95.
    forecasts = pd.DataFrame([
        forecast('2026-10-02', '2026-10-05', 0.02, 100, 94, 96),
    ])
    ledger = HashLedger()
    equity, trades, signals, metrics = run_backtest(
        forecasts, ledger, initial_capital=1000., threshold=.001,
        max_allocation=.5, fee_bps=0, slippage_bps=0,
        stop_loss_pct=.05,
    )
    assert list(trades['action']) == ['BUY', 'SELL']
    assert list(trades['reason']) == ['STRATEGY', 'STOP_LOSS_INTRADAY']
    assert list(trades['fill_price']) == [100., 95.]
    assert equity.iloc[0]['shares'] == 0
    assert equity.iloc[0]['portfolio_equity'] == 975.
    assert bool(signals.iloc[0]['stop_loss_triggered'])
    assert metrics['stop_loss_count'] == 1
    assert ledger.verify()


def test_gap_down_stop_fills_at_open_not_at_stop_level():
    # Old stop is 95, but the next session opens at 90: fill at 90.
    forecasts = pd.DataFrame([
        forecast('2026-10-02', '2026-10-05', .02, 100, 100, 100),
        forecast('2026-10-05', '2026-10-06', .02, 90, 85, 87),
    ])
    ledger = HashLedger()
    equity, trades, signals, metrics = run_backtest(
        forecasts, ledger, initial_capital=1000., threshold=.001,
        max_allocation=.5, fee_bps=0, slippage_bps=0,
        stop_loss_pct=.05,
    )
    assert list(trades['action']) == ['BUY', 'SELL']
    assert trades.iloc[1]['reason'] == 'STOP_LOSS_GAP'
    assert trades.iloc[1]['fill_price'] == 90.
    assert equity.iloc[-1]['portfolio_equity'] == 950.
    assert signals.iloc[-1]['decision'] == 'BUY'  # strategy asked to buy
    assert signals.iloc[-1]['risk_approved_action'] == 'SELL'  # risk overrode
    assert metrics['stop_loss_count'] == 1
    assert ledger.verify()


def test_stop_not_triggered_if_low_stays_above_threshold():
    forecasts = pd.DataFrame([
        forecast('2026-10-02', '2026-10-05', .02, 100, 96, 102),
    ])
    ledger = HashLedger()
    equity, trades, signals, metrics = run_backtest(
        forecasts, ledger, initial_capital=1000., threshold=.001,
        max_allocation=.5, fee_bps=0, slippage_bps=0,
    )
    assert len(trades) == 1
    assert equity.iloc[-1]['shares'] == 5
    assert not bool(signals.iloc[0]['stop_loss_triggered'])
    assert metrics['stop_loss_count'] == 0


def test_portfolio_weighted_average_entry_and_reset():
    portfolio = Portfolio(cash=1000.)
    portfolio.execute('BUY', 2, 100, fee_bps=0, slippage_bps=0)
    portfolio.execute('BUY', 2, 110, fee_bps=0, slippage_bps=0)
    assert portfolio.shares == 4
    assert portfolio.avg_entry_price == 105.
    portfolio.execute('SELL', 4, 100, fee_bps=0, slippage_bps=0)
    assert portfolio.shares == 0
    assert portfolio.avg_entry_price is None
