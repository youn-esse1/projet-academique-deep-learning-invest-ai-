# Invest AI
### Multi-Agent Financial Simulation Powered by Deep Learning and Blockchain

**Academic Project — GSTR S3 | 2026–2027**

Invest AI is an experimental financial simulation platform developed around Intel Corporation (NASDAQ: INTC). It combines time-series Deep Learning models, autonomous software agents, portfolio risk management, simulated trade execution, and a local blockchain-inspired audit ledger.

The platform covers the complete workflow:

**Market Data → Feature Engineering → Prediction → Strategy → Risk → Execution → Portfolio → Blockchain Audit**

> **Important:** Invest AI is a research and paper-trading project. It does not provide financial advice and does not transmit real market orders.

---

## 1. Project Overview

The objective is to design and evaluate an integrated financial decision system capable of:

- Processing historical and intraday market data.
- Extracting causal market features.
- Predicting short-term market opportunities.
- Combining TCN and GRU neural networks.
- Coordinating four specialized software agents.
- Applying independent portfolio risk controls.
- Simulating orders and transaction costs.
- Recording decisions and transactions in a hash-linked ledger.
- Monitoring the system through a Streamlit dashboard.

The final operational implementation is based on **V5**. V6 was developed as an experimental challenger and was not promoted to the official portfolio.

## 2. Final Project Results

### Official simulation

| Metric | Final result |
|---|---:|
| Initial capital | $1,000,000.00 |
| Final equity | $999,539.95 |
| Realized net P&L | -$460.05 |
| Total return | -0.0460% |
| Completed round-trip trades | 1 |
| Open positions | 0 |
| Pending orders | 0 |
| Blockchain blocks | 6,160 |
| Blockchain integrity | PASSED |
| Last checkpoint | December 4, 2026, 21:00 UTC |

The only confirmed completed trade occurred on December 1, 2026.

It generated a gross profit of approximately $139.08, but total modeled transaction costs of approximately $599.13 resulted in a net loss of $460.05.

The final active policy was `ranked_fixed_v1`. The December 1 trade was executed under the preceding `active_exposure_v1` policy.

The official campaign was completed on December 4, 2026.

These results demonstrate the technical operation and auditability of the platform, not a profitable or statistically validated trading strategy.

---

## 3. System Architecture

### High-level architecture

```text
             MARKET DATA SOURCES
                      |
             +--------+--------+
             |                 |
          Alpaca            Yahoo
          SIP 1m           Daily OHLCV
             |                 |
             +--------+--------+
                      |
               DATA INGESTION
                      |
              1m / 5m Aggregation
                      |
              Daily Context Engine
                      |
               FEATURE ENGINE
                 19 FEATURES
                      |
              PREDICTION AGENT
                 /         \
               TCN         GRU
                 \         /
                  ENSEMBLE
                      |
               STRATEGY AGENT
                      |
                 RISK AGENT
                      |
              EXECUTION AGENT
                      |
              VIRTUAL PORTFOLIO
                      |
                SQLite State
                      |
                 HASH LEDGER
                      |
               STREAMLIT UI
```

### Main components

| Component | Responsibility |
|---|---|
| Ingestion | Retrieves and validates market data |
| Feature Engine | Calculates the 19 model inputs |
| Prediction Agent | Generates multi-horizon predictions |
| Strategy Agent | Selects BUY, HOLD or SELL decisions |
| Risk Agent | Validates exposure and risk constraints |
| Execution Agent | Simulates orders and trade exits |
| Orchestrator | Coordinates the agents |
| Portfolio Store | Maintains cash, equity and positions |
| HashLedger | Records and verifies event integrity |
| Dashboard | Displays system and simulation information |

---

## 4. Data Engineering

### Data sources

**Alpaca SIP**

Intraday market data at one-minute resolution.

**Yahoo Finance**

Historical daily OHLCV data used to provide previous-session context.

### Dataset coverage

| Dataset | Records | Period |
|---|---:|---|
| Regular 1-minute candles | 201,120 | Nov. 2024 – Nov. 2026 |
| Regular 5-minute candles | 40,224 | Nov. 2024 – Nov. 2026 |
| Daily candles | 6,766 | Jan. 2000 – Nov. 2026 |
| Trading sessions | 518 | Intraday dataset |

The intraday pipeline includes:

- Regular trading-session filtering.
- Duplicate detection.
- Missing-minute validation.
- One-minute to five-minute aggregation.
- OHLCV consistency checks.
- Daily context alignment.
- Historical overlap verification.
- Incremental ingestion.

### Data integrity

The system enforces temporal causality:

- Only completed candles are used.
- The daily context comes from the previous trading session.
- Future observations are excluded from feature calculations.
- Training scalers are fitted using training data only.
- Missing intraday intervals are not silently interpolated.

---

## 5. Feature Engineering

The V5 Feature Engine produces 19 explanatory variables.

### Intraday features (12)

1. `return_1`
2. `candle_body`
3. `range_pct`
4. `close_location`
5. `log_volume`
6. `relative_volume_12`
7. `momentum_6`
8. `volatility_12`
9. `rsi_14`
10. `atr_14_pct`
11. `ema_gap_12`
12. `session_progress`

### Daily features (7)

1. `daily_return`
2. `daily_momentum_5`
3. `daily_momentum_20`
4. `daily_volatility_20`
5. `daily_rsi_14`
6. `daily_ema_gap_50`
7. `daily_relative_volume`

The feature engine uses completed five-minute candles and previous-session daily information.

---

## 6. Deep Learning Models

V5 combines two neural network architectures.

### Temporal Convolutional Network (TCN)

A causal temporal convolutional network designed to capture temporal dependencies without accessing future observations.

- Parameters: 18,214
- Selected window: 16 candles
- Dilated causal convolutions
- Residual temporal blocks
- Multi-task prediction heads

### Gated Recurrent Unit (GRU)

A recurrent neural network designed to model sequential dependencies through update and reset gates.

- Parameters: 11,622
- Training window: 12 candles
- Recurrent temporal processing
- Multi-task prediction heads

### Ensemble

The final ensemble combines the two model predictions with equal weights:

```python
ensemble_prediction = (
    0.5 * tcn_prediction
    + 0.5 * gru_prediction
)
```

### Prediction horizons

The system evaluates three horizons:

- 15 minutes
- 30 minutes
- 60 minutes

### Final model run

```text
Model run ID:
20261127T040641047972Z
```

Model artifacts and training histories are stored locally under:

```text
results/experiments/v5/final_models/
    20261127T040641047972Z/
```

### Training methodology

| Dataset split | Sessions |
|---|---:|
| Training | 410 |
| Early stopping | 30 |
| Holdout | 78 |

The final holdout covers August 7 to November 25, 2026.

### Holdout evaluation

| Horizon | ROC-AUC | Average Precision | Brier Score | Log Loss |
|---|---:|---:|---:|---:|
| 15 min | 0.614821 | 0.246067 | 0.132527 | 0.433099 |
| 30 min | 0.561810 | 0.274488 | 0.170004 | 0.522741 |
| 60 min | 0.541338 | 0.321441 | 0.199227 | 0.588097 |

The results indicate limited predictive discrimination, particularly at longer horizons.

---

## 7. Multi-Agent System

The platform contains four specialized software agents.

### 1. Prediction Agent

Responsibilities:

- Loads frozen TCN and GRU checkpoints.
- Validates model artifacts.
- Processes the latest valid features.
- Generates predictions for 15, 30 and 60 minutes.
- Returns predicted net returns and profit probabilities.

### 2. Strategy Agent

Responsibilities:

- Evaluates model predictions.
- Applies the active trading policy.
- Selects BUY, HOLD or SELL.
- Rejects invalid and stale predictions.
- Prevents duplicate positions.

### 3. Risk Agent

Responsibilities:

- Validates portfolio exposure.
- Calculates position quantity.
- Estimates transaction costs.
- Calculates planned risk.
- Rejects decisions that violate risk constraints.

### 4. Execution Agent

Responsibilities:

- Simulates BUY and SELL fills.
- Applies slippage and commissions.
- Tracks cash and positions.
- Handles stop-loss execution.
- Handles time-based exits.
- Detects opening gaps.

The orchestrator coordinates these components and maintains chronological execution.

---

## 8. Risk Management and Execution

The V5 risk configuration includes:

| Parameter | Configuration |
|---|---:|
| Maximum allocation | 20% |
| Planned risk budget | 0.5% |
| Daily loss limit | 2% |
| Maximum drawdown | 10% |
| Indicative stop-loss | 1.5% |
| Maximum simultaneous positions | 1 |
| Commission | 0.10% per side |
| Slippage | 0.05% per side |

### Execution methodology

- Signal generation occurs after a completed five-minute candle.
- Entry is simulated using the following minute's open.
- Exits are controlled by stop-loss or the selected time horizon.
- Transaction costs are included in net P&L.
- Positions are not intentionally carried overnight.

A stop-loss is not a guaranteed maximum loss. Opening gaps can produce losses larger than the planned risk.

---

## 9. Blockchain and Persistence

### SQLite

SQLite is used for persistent simulation state, portfolio information and operational checkpoints.

### HashLedger

The project implements a local hash-linked ledger using SHA-256.

Each event contains:

- Block index.
- Timestamp.
- Event type.
- Event payload.
- Previous block hash.
- Current block hash.

The ledger supports integrity verification and historical event auditing.

**Technical distinction:** this is a local blockchain-inspired audit ledger, not a decentralized public blockchain. It does not implement a distributed validator network or consensus protocol.

### Final official audit

```text
Total blocks: 6160
Integrity: True

PAPER_TRADE: 2
PREDICTION: 85
STRATEGY_DECISION: 85
RISK_DECISION: 1
ORDER_SUBMITTED: 1
SESSION_CLOSED: 5
SIGNAL_SKIPPED: 40
```

The two PAPER_TRADE events correspond to the BUY and SELL of the single completed trade.

---

## 10. Streamlit Dashboard

The dashboard provides three main sections:

### Live Trading

Displays:

- Portfolio equity.
- Realized and unrealized P&L.
- Open positions.
- Trading policy.
- Blockchain status.
- Latest operational information.

### Research & History

Provides access to historical model and experiment information.

### Strategy Comparison

Allows comparison of different strategy and model results.

Run the dashboard from the project root:

```bash
.venv-dashboard/bin/python -m streamlit run src/dashboard/app.py \
    --server.address 127.0.0.1 \
    --server.port 8501
```

Open:

http://localhost:8501

The dashboard does not transmit real broker orders.

---

## 11. Repository Structure

```text
invest_ai/
│
├── README.md
├── pytest.ini
├── .gitignore
├── .env.example
│
├── .streamlit/
│   └── config.toml
│
├── config/
│   └── settings.py
│
├── src/
│   ├── agents/
│   ├── blockchain/
│   ├── dashboard/
│   ├── data/
│   ├── ingestion/
│   ├── ml/
│   ├── research/
│   ├── simulation/
│   └── utils/
│
├── tests/
│   ├── support/
│   ├── regression/
│   │   └── v5/
│   └── test_*.py
│
├── data/                 # Local, Git-ignored
├── models/               # Local, Git-ignored
├── results/              # Local, Git-ignored
├── backups/              # Local, Git-ignored
│
├── notebooks/
├── reports/
├── docs/
│   └── legacy/
│
├── requirements.txt
├── requirements-v5-gpu.txt
└── requirements-dashboard.txt
```

The data, model checkpoints, operational databases, results and backups are deliberately excluded from Git.

---

## 12. Installation and Configuration

### Requirements

The tested development environment uses:

- Ubuntu 26.04 through WSL.
- Python 3.14.4.
- PyTorch with CUDA support.
- pandas and NumPy.
- Alpaca-py.
- yfinance.
- scikit-learn.
- Streamlit.
- Plotly.
- SQLite.

### Machine Learning environment

```bash
python3.14 -m venv .venv-v5-gpu

source .venv-v5-gpu/bin/activate

python -m pip install --upgrade pip

python -m pip install -r requirements-v5-gpu.txt
```

The GPU requirements pin a CUDA-specific PyTorch build. A compatible CUDA environment and driver are required.

### Dashboard environment

```bash
python3.14 -m venv .venv-dashboard

source .venv-dashboard/bin/activate

python -m pip install --upgrade pip

python -m pip install -r requirements-dashboard.txt
```

### API configuration

Create a local environment file:

```bash
cp .env.example .env
```

Configure the Alpaca credentials:

```env
ALPACA_API_KEY=your_api_key
ALPACA_SECRET_KEY=your_secret_key
```

Never commit `.env` or share API credentials.

---

## 13. Testing and Validation

The project includes historical unit tests and automated V5 agent regression tests.

### Complete pytest suite

```bash
.venv/bin/python -m pytest -v tests
```

### Current validation baseline

As of December 7, 2026:

| Test category | Passed |
|---|---:|
| Historical tests | 9 |
| Strategy Agent | 8 |
| Risk Agent | 12 |
| Execution Agent | 9 |
| **Total** | **38** |

### V5 orchestrator self-test

```bash
.venv-v5-gpu/bin/python -m src.simulation.delayed_live_v5 \
    --self-test
```

### Ranked Fixed self-test

```bash
.venv-v5-gpu/bin/python -m src.simulation.delayed_live_v5 \
    --self-test-ranked
```

Both self-tests use synthetic scenarios.

They validate order handling, portfolio accounting, policy transitions, risk limits, restart recovery and blockchain integrity.

They do not represent new market simulations.

---

## 14. Historical Research and Model Evolution

The project evolved through several research versions.

| Version | Main contribution |
|---|---|
| V1 | Initial daily GRU forecasting and simulation |
| V2 | Stop-loss and portfolio risk improvements |
| V4 | Intraday TCN and multi-agent architecture |
| V5 | Multi-horizon TCN/GRU, causal features and cost-aware labels |
| V6 | Experimental challenger architecture |

V5 was retained as the official model generation.

V6 remained research-only and did not replace the official V5 checkpoints.

Historical experiment outputs are kept separately from the official operational portfolio.

---

## 15. Limitations

The following limitations must be considered when interpreting results:

1. The project focuses on a single asset, INTC.
2. Short-term market prediction remains uncertain.
3. The holdout predictive metrics are relatively modest.
4. The official campaign contains only one completed round-trip trade.
5. OHLC-based execution does not fully reproduce order-book dynamics.
6. Real-world latency, liquidity and market impact are not completely modeled.
7. Stop-loss execution can be affected by market gaps.
8. The local ledger is not a decentralized blockchain.
9. Historical backtest performance does not guarantee future performance.
10. The system has not been validated as a profitable live trading strategy.

---

## 16. Future Improvements

Potential future research directions include:

- Multi-asset validation.
- More robust probability calibration.
- Improved transaction-cost estimation.
- Order-book and liquidity modeling.
- Expanded walk-forward evaluation.
- Better execution latency modeling.
- Automated data-quality monitoring.
- Further blockchain audit capabilities.
- More extensive out-of-sample testing.

Any future model or strategy should be evaluated chronologically, with transaction costs and strict separation between training, calibration and holdout datasets.

---

## 17. Project Conclusion

Invest AI demonstrates the integration of Deep Learning, multi-agent software architecture, financial risk management, virtual trade execution and cryptographic event auditing.

The principal contribution is the development of an end-to-end experimental platform that connects market data to predictions, decisions, virtual transactions and verifiable event history.

The final official simulation ended with a net loss of $460.05 on a starting capital of $1,000,000. This outcome is reported transparently and highlights the importance of transaction costs and rigorous out-of-sample validation.

The project should therefore be understood as an engineering and research prototype rather than a proven profitable trading system.

---

## Project Metadata

- **Project:** Invest AI
- **Academic context:** GSTR S3
- **Academic year:** 2026–2027
- **Final operational model:** V5
- **Asset:** Intel Corporation (INTC)
