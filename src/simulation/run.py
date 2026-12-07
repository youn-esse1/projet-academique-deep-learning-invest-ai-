"""Run an out-of-sample historical replay; each execution gets its own folder."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from config import settings as cfg
from src.agents.prediction_agent import PredictionAgent
from src.blockchain.ledger import HashLedger
from src.data.data_preparation import load_data, validate_data
from src.simulation.backtest import run_backtest


def main(argv=None):
    parser = argparse.ArgumentParser(description='Out-of-sample historical paper simulation.')
    parser.add_argument('--start', default=cfg.DEFAULT_SIM_START)
    parser.add_argument('--end', default=cfg.DEFAULT_SIM_END)
    parser.add_argument('--capital', type=float, default=cfg.INITIAL_CAPITAL)
    parser.add_argument('--threshold', type=float, default=cfg.SIGNAL_THRESHOLD)
    parser.add_argument('--allocation', type=float, default=cfg.MAX_ALLOCATION)
    parser.add_argument('--stop-loss-pct', type=float, default=cfg.STOP_LOSS_PCT)
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='Optional explicit folder; omit to create a unique experiment directory.')
    args = parser.parse_args(argv)
    if args.capital <= 0 or args.threshold < 0:
        raise ValueError('Capital must be positive and threshold non-negative.')

    agent = PredictionAgent(cfg.MODEL_PATH)
    df = load_data(cfg.DATA_PATH)
    validate_data(df)
    forecasts = agent.forecast_period(df, args.start, args.end)
    ledger = HashLedger()
    raw_hash = hashlib.sha256(cfg.DATA_PATH.read_bytes()).hexdigest()
    ledger.append('RUN_STARTED', {
        'ticker': cfg.TICKER,
        'model_cutoff': str(agent.checkpoint['as_of']),
        'dataset_file_sha256': raw_hash,
        'requested_start': args.start,
        'requested_end': args.end,
        'stop_loss_pct': args.stop_loss_pct,
        'note': 'Historical replay only; no brokerage or live execution.',
    })
    equity, trades, signals, metrics = run_backtest(
        forecasts, ledger, initial_capital=args.capital,
        threshold=args.threshold, max_allocation=args.allocation,
        fee_bps=cfg.FEE_BPS, slippage_bps=cfg.SLIPPAGE_BPS,
        stop_loss_pct=args.stop_loss_pct,
    )
    ledger.append('RUN_FINISHED', metrics)
    if not ledger.verify():
        raise RuntimeError('Ledger integrity check failed.')

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output_dir = args.output_dir or (cfg.RESULTS_DIR / 'experiments' / f'stoploss_v2_{stamp}')
    if not output_dir.is_absolute():
        output_dir = cfg.ROOT / output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f'Result directory is not empty: {output_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)

    equity.to_csv(output_dir / 'portfolio_history.csv', index=False)
    trades.to_csv(output_dir / 'trades.csv', index=False)
    signals.to_csv(output_dir / 'signals.csv', index=False)
    ledger_file = output_dir / f'ledger_{stamp}.jsonl'
    ledger.save_jsonl(ledger_file)
    metrics.update({
        'ledger_file': ledger_file.name,
        'ledger_valid': True,
        'model_cutoff': str(agent.checkpoint['as_of']),
        'dataset_sha256': raw_hash,
        'replay_not_live': True,
        'experiment_version': 'v2_fixed_stoploss',
    })
    (output_dir / 'simulation_metrics.json').write_text(
        json.dumps(metrics, indent=2), encoding='utf-8',
    )
    print('Historical replay V2 complete (NOT live trading).')
    print(json.dumps(metrics, indent=2))
    print(f'All results saved to: {output_dir}')
    print(f'Hash-chain saved to: {ledger_file}')
    return metrics


if __name__ == '__main__':
    main()
