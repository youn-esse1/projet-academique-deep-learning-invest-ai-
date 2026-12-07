# Invest AI V2 - stop-loss experiment (not official investment)

This patch modifies only 8 existing source/test files and adds this guide. It does **not** contain or replace your Intel CSV, trained GRU model, portfolio results, or blockchain ledgers. It does **not** execute any trades.

## What changed

- `src/agents/risk_agent.py`: add a fixed 5% stop below the held position's weighted-average fill price. Keep the 50% allocation cap.
- `src/simulation/portfolio.py`: track weighted-average entry price and reset it when all shares are sold.
- `src/ml/predict.py`: include the session `Low` for backtesting protective orders. The GRU prediction still uses **only known prior returns**.
- `src/simulation/backtest.py`: honor stop-loss at the **open** (gap below stop -> fill at open) and later **intraday** (Low crosses stop -> approximate fill at stop). Apply the same fees and adverse slippage as other paper orders. Log `STOP_LOSS_TRIGGERED` in the hash chain.
- `src/simulation/run.py`: each run is saved to a new `results/experiments/stoploss_v2_<timestamp>/` directory by default; never overwrite the V1 baseline outputs.
- `config/settings.py`: set `STOP_LOSS_PCT = 0.05`.
- `dashboard/app.py`: sidebar selector for original baseline V1 and any V2 experiment runs.
- `tests/test_simulation.py`: tests for intraday stops, gaps, no-stop cases, average entry price, and original next-open execution.

## Install in WSL Ubuntu

In the VS Code terminal, from `~/projects/invest_ai`:

```bash
source .venv/bin/activate
# Keep a backup of your existing source files first:
tar -czf invest_ai_v1_code_backup.tar.gz src config dashboard tests
# Place the downloaded ZIP in the current project directory, then:
unzip -o invest_ai_v2_stoploss_patch.zip -d .
```

Your existing files in `results/`, `models/`, and `data/` are not part of the patch.

## Check and run V2

```bash
python -m pytest -q
python -m src.simulation.run --start 2026-10-05 --end 2026-11-20 --stop-loss-pct 0.05
python -m streamlit run dashboard/app.py
```

Select the new V2 experiment from the dashboard sidebar. Its results, trades and ledger are in a new folder. The original `results/portfolio_history.csv`, `results/simulation_metrics.json`, and ledger files remain unchanged.

You can experiment with different values (`--stop-loss-pct 0.03`, `--stop-loss-pct 0.07`), but do so only on a **development period**. Keep the official simulation ending December 4, 2026 separate, with fresh $1,000,000 capital and no future-price lookahead.

## Financial limitations

A stop-loss is not a guarantee: an overnight gap may fill worse than the stop. OHLC candles do not reveal the complete intraday price path. The intraday model assumes a protective order resting throughout the session and approximates a fill at the stop minus slippage. Additional halts, spreads, and execution delays are not modeled. The goal here is educational risk-management testing, not evidence of profitable trading.
