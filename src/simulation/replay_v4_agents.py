
# ============================================================
# INVEST AI V4 - INTEGRATED FOUR-AGENT REPLAY
# ============================================================

# 1. IMPORTS

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents.tcn_v4_prediction_agent import (
    TCNV4PredictionAgent
)

from src.agents.strategy_v4_agent import (
    StrategyV4Agent
)

from src.agents.risk_v4_agent import (
    RiskV4Agent
)

from src.agents.execution_v4_agent import (
    ExecutionV4Agent
)
from collections import Counter
from datetime import datetime, timezone
from uuid import uuid4

from src.blockchain.ledger import HashLedger

# ============================================================
# 2. CONFIGURATION
# ============================================================

DATASET_PATH = Path(
    "data/processed/intel_intraday_v4.npz"
)

PREDICTIONS_PATH = Path(
    "results/experiments/tcn_intraday_v4/"
    "validation_predictions.csv"
)

BARS_PATH = Path(
    "data/raw/intel_1m_tcn_v4_validation_full.csv"
)

OUTPUT_DIR = Path(
    "results/experiments/"
    "tcn_v4_full_validation_blockchain"
)

INITIAL_CAPITAL = 1_000_000.0

HORIZON_MINUTES = 15
BUY_THRESHOLD = 0.40
ENTRY_DELAY_MINUTES = 1


# ============================================================
# 3. LOAD 1-MINUTE MARKET DATA
# ============================================================

def load_bars():

    bars = pd.read_csv(BARS_PATH)

    bars["Datetime"] = pd.to_datetime(
        bars["Datetime"], utc=True
    )

    bars = bars.sort_values(
        "Datetime"
    ).reset_index(drop=True)

    if bars["Datetime"].duplicated().any():
        raise ValueError(
            "Duplicate 1-minute candles"
        )

    # Keep NY regular trading session only
    local = bars["Datetime"].dt.tz_convert(
        "America/New_York"
    )

    minute = (
        local.dt.hour * 60
        + local.dt.minute
    )

    bars = bars.loc[
        (minute >= 570) & (minute < 960)
    ].copy()

    if bars.empty:
        raise ValueError(
            "No regular-session candles found"
        )

    session_names = set(
        bars["Datetime"]
        .dt.tz_convert("America/New_York")
        .dt.strftime("%Y-%m-%d")
    )

    return bars, session_names


# ============================================================
# 4. GENERATE TCN SIGNALS
# ============================================================

def build_signals(
    prediction_agent,
    available_sessions
):

    with np.load(
        DATASET_PATH,
        allow_pickle=False
    ) as data:

        X_val = data["X_val"]

        sessions = data["sessions_val"]

        decision_times = data[
            "decision_time_val"
        ]

        entry_times = data[
            "entry_time_val"
        ]

    saved = pd.read_csv(
        PREDICTIONS_PATH
    )

    if len(saved) != len(X_val):
        raise ValueError(
            "Validation predictions and dataset "
            "do not align"
        )

    signals = {}
    checked = 0

    for idx, day in enumerate(sessions):

        if str(day) not in available_sessions:
            continue

        decision_time = pd.Timestamp(
            decision_times[idx]
        ).tz_convert("UTC")

        original_entry = pd.Timestamp(
            entry_times[idx]
        ).tz_convert("UTC")

        saved_time = pd.Timestamp(
            saved.loc[idx, "decision_time"]
        ).tz_convert("UTC")

        if (
            decision_time != original_entry
            or decision_time != saved_time
        ):
            raise ValueError(
                f"Timestamp mismatch at index {idx}"
            )

        # Actual Deep Learning inference
        prediction = prediction_agent.predict(
            X_val[idx]
        )

        p_buy = prediction["horizons"][
            "15m"
        ]["probabilities"]["BUY"]

        # Reproduce saved validation prediction
        expected = float(
            saved.loc[idx, "prob_buy_15m"]
        )

        if abs(p_buy - expected) > 1e-5:
            raise ValueError(
                f"Prediction mismatch at index {idx}"
            )

        # Enter one minute after signal timestamp
        actual_entry_time = (
            decision_time
            + pd.Timedelta(
                minutes=ENTRY_DELAY_MINUTES
            )
        )

        if actual_entry_time in signals:
            raise ValueError(
                "Duplicate signal entry time"
            )

        signals[actual_entry_time] = {
            "decision_time": decision_time,
            "prediction": prediction,
            "buy_probability": float(p_buy),
        }

        checked += 1

    return signals, checked


# ============================================================
# 5. INTEGRATED REPLAY
# ============================================================

def run_replay():

    bars, session_names = load_bars()

    # ----------------------------------------
    # Initialize our four agents
    # ----------------------------------------

    prediction_agent = (
        TCNV4PredictionAgent()
    )

    strategy_agent = StrategyV4Agent(
        horizon_minutes=HORIZON_MINUTES,
        min_buy_probability=BUY_THRESHOLD
    )

    risk_agent = RiskV4Agent()

    execution_agent = ExecutionV4Agent(
        initial_capital=INITIAL_CAPITAL
    )
    # ============================================================
    # INITIALIZE OUR EXISTING BLOCKCHAIN
    # ============================================================

    ledger = HashLedger()

    # ----------------------------------------
    # Generate real TCN predictions
    # ----------------------------------------

    signals, count = build_signals(
        prediction_agent,
        session_names
    )

    available_times = set(
        bars["Datetime"]
    )

    missing = sorted(
        set(signals) - available_times
    )

    if missing:
        raise ValueError(
            f"Missing entry candles: {missing[:3]}"
        )

    print(
        "\n===== INVEST AI V4 - INTEGRATED REPLAY ====="
    )

    print(
        "Data: FULL validation period"
    )

    print("Sessions:", len(session_names))

    print(
        "TCN predictions verified:",
        count
    )

    print(
        "Entry delay:",
        ENTRY_DELAY_MINUTES,
        "minute"
    )

    print("Risk controls: ON")
    print("Independent TEST: not used")

    decisions = []

    current_day = None
    session_start_equity = None

    worst_minute_close_drawdown = 0.0

    # ========================================================
    # 6. PROCESS MARKET CANDLES CHRONOLOGICALLY
    # ========================================================

    for bar in bars.itertuples(index=False):

        time = bar.Datetime

        local_day = (
            time.tz_convert("America/New_York")
            .strftime("%Y-%m-%d")
        )

        # ----------------------------------------
        # Start of a new trading session
        # ----------------------------------------

        if local_day != current_day:

            if execution_agent.position is not None:
                raise RuntimeError(
                    "Unexpected overnight position"
                )

            current_day = local_day

            session_start_equity = (
                execution_agent.snapshot()["equity"]
            )

        # ====================================================
        # 7. CHECK FOR A NEW TCN SIGNAL
        # ====================================================

        if time in signals:

            signal = signals[time]

            portfolio = (
                execution_agent.snapshot()
            )

            # Strategy Agent
            strategy = strategy_agent.decide(
                signal["prediction"],
                position_open=portfolio[
                    "position_open"
                ],
                exit_due=False
            )

            # ============================================================
            # BLOCKCHAIN: PREDICTION AGENT
            # ============================================================

            ledger.append(
                "PREDICTION",
                {
                    "model": "TCN V4 Multi-Horizon",
                    "signal_time": (
                        signal["decision_time"].isoformat()
                    ),
                    "candidate_entry_time": time.isoformat(),
                    "horizons": signal["prediction"]["horizons"],
                },
                timestamp=time.isoformat()
            )

            # ============================================================
            # BLOCKCHAIN: STRATEGY AGENT
            # ============================================================

            ledger.append(
                "STRATEGY_DECISION",
                {
                    "time": time.isoformat(),
                    "action": strategy["action"],
                    "reason": strategy["reason"],
                    "buy_probability": signal["buy_probability"],
                    "horizon_minutes": HORIZON_MINUTES,
                },
                timestamp=time.isoformat()
            )


            log = {
                "decision_time": (
                    signal["decision_time"].isoformat()
                ),
                "candidate_entry_time": (
                    time.isoformat()
                ),
                "buy_probability": (
                    signal["buy_probability"]
                ),
                "strategy_action": (
                    strategy["action"]
                ),
                "strategy_reason": (
                    strategy["reason"]
                ),
                "risk_approved": False,
                "execution_quantity": 0,
                "final_reason": (
                    strategy["reason"]
                ),
            }

            # ================================================
            # 8. BUY DECISION
            # ================================================

            if strategy["action"] == "BUY":

                market_close = pd.Timestamp(
                    f"{local_day} 16:00",
                    tz="America/New_York"
                ).tz_convert("UTC")

                planned_exit = (
                    time
                    + pd.Timedelta(
                        minutes=HORIZON_MINUTES
                    )
                )

                # No new trade that cannot finish
                # during regular market hours
                if planned_exit > market_close:

                    log["final_reason"] = (
                        "Too late for same-day exit"
                    )

                else:

                    # ----------------------------------------
                    # Risk Agent
                    # ----------------------------------------

                    approval = risk_agent.evaluate(
                        strategy,
                        cash=portfolio["cash"],
                        equity=portfolio["equity"],
                        peak_equity=portfolio[
                            "peak_equity"
                        ],
                        session_start_equity=(
                            session_start_equity
                        ),
                        reference_price=float(
                            bar.Open
                        ),
                        position_quantity=portfolio[
                            "position_quantity"
                        ]
                    )
                    # ============================================================
                    # BLOCKCHAIN: RISK AGENT
                    # ============================================================

                    ledger.append(
                        "RISK_DECISION",
                        {
                            "time": time.isoformat(),
                            "requested_action": strategy["action"],
                            "risk_result": approval,
                            "portfolio_before": portfolio,
                        },
                        timestamp=time.isoformat()
                    )

                    log["risk_approved"] = (
                        approval["approved"]
                    )

                    log["final_reason"] = (
                        approval["reason"]
                    )

                    # ----------------------------------------
                    # Execution Agent
                    # ----------------------------------------

                    if approval["approved"]:

                        filled = execution_agent.buy(
                            approval,
                            raw_open=float(bar.Open),
                            entry_time=time,
                            horizon_minutes=(
                                HORIZON_MINUTES
                            )
                        )
                        # ============================================================
                        # BLOCKCHAIN: VIRTUAL BUY
                        # ============================================================

                        ledger.append(
                            "PAPER_TRADE",
                            {
                                "side": "BUY",
                                "execution": filled,
                                "portfolio_after": execution_agent.snapshot(),
                            },
                            timestamp=time.isoformat()
                        )

                        log["execution_quantity"] = (
                            filled["quantity"]
                        )

                        log["final_reason"] = (
                            "BUY executed"
                        )

            decisions.append(log)


        # ====================================================
        # 9. MONITOR OPEN POSITION
        # ====================================================

        if execution_agent.position is not None:

            sell_event = execution_agent.process_bar(
                bar_time=time,
                open_price=bar.Open,
                high=bar.High,
                low=bar.Low,
                close=bar.Close
            )

            if sell_event is not None:

                exit_time = sell_event["exit_time"]

                # --------------------------------------------
                # BLOCKCHAIN: STOP-LOSS EVENT
                # --------------------------------------------

                if sell_event["reason"] == "STOP_LOSS":

                    ledger.append(
                        "STOP_LOSS_TRIGGERED",
                        {
                            "entry_time": sell_event["entry_time"],
                            "exit_time": exit_time,
                            "exit_price": sell_event["exit_raw_price"],
                            "quantity": sell_event["quantity"],
                        },
                        timestamp=exit_time
                    )

                # --------------------------------------------
                # BLOCKCHAIN: VIRTUAL SELL
                # --------------------------------------------

                ledger.append(
                    "PAPER_TRADE",
                    {
                        "side": "SELL",
                        "execution": sell_event,
                    },
                    timestamp=exit_time
                )

                # --------------------------------------------
                # BLOCKCHAIN: PORTFOLIO AFTER SELL
                # --------------------------------------------

                ledger.append(
                    "PORTFOLIO_MARK",
                    {
                        "time": exit_time,
                        "portfolio": execution_agent.snapshot(),
                    },
                    timestamp=exit_time
                )

        # ====================================================
        # 9.1 UPDATE EQUITY FOR EVERY MARKET CANDLE
        # ====================================================

        snapshot = execution_agent.snapshot()

        worst_minute_close_drawdown = min(
            worst_minute_close_drawdown,
            snapshot["drawdown_pct"]
        )

    # ========================================================
    # 10. VERIFY FINAL STATE
    # ========================================================


    if execution_agent.position is not None:
        raise RuntimeError(
            "Position remains open at end of replay"
        )

    if len(decisions) != len(signals):
        raise RuntimeError(
            "Some signals were not processed"
        )

    trades = pd.DataFrame(
        execution_agent.trades
    )

    final = execution_agent.snapshot()

    net_pnl = (
        final["cash"] - INITIAL_CAPITAL
    )

    gross_pnl = (
        float(trades["gross_pnl"].sum())
        if not trades.empty else 0.0
    )

    costs = (
        float(trades["trading_costs"].sum())
        if not trades.empty else 0.0
    )

    if abs(net_pnl - (gross_pnl - costs)) > 0.02:
        raise RuntimeError(
            "P&L reconciliation failed"
        )

    # ========================================================
    # 11. COMPUTE METRICS
    # ========================================================

    metrics = {
        "scope": (
            "Full validation replay - "
            "used for model selection"
        ),
        "initial_capital": INITIAL_CAPITAL,
        "final_capital": float(
            final["cash"]
        ),
        "net_pnl": float(net_pnl),
        "return_pct": float(
            100 * net_pnl / INITIAL_CAPITAL
        ),
        "gross_pnl": gross_pnl,
        "trading_costs": costs,
        "candidate_signals": len(decisions),
        "executed_buys": int(
            sum(
                d["execution_quantity"] > 0
                for d in decisions
            )
        ),
        "completed_trades": len(trades),
        "stop_loss_exits": (
            int(
                (trades["reason"] == "STOP_LOSS").sum()
            )
            if not trades.empty else 0
        ),
        "time_exits": (
            int(
                (trades["reason"] == "TIME_EXIT").sum()
            )
            if not trades.empty else 0
        ),
        "win_rate_pct": (
            float(
                100 * (
                    trades["net_pnl"] > 0
                ).mean()
            )
            if not trades.empty else 0.0
        ),
        "worst_minute_close_drawdown_pct": (
            float(
                worst_minute_close_drawdown
            )
        ),
    }


    # ============================================================
    # SAVE AND VERIFY OUR EXISTING SHA-256 BLOCKCHAIN
    # ============================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Record the replay summary as the last event
    last_market_time = (
        bars["Datetime"].iloc[-1]
        + pd.Timedelta(minutes=1)
    )

    ledger.append(
        "REPLAY_SUMMARY",
        metrics.copy(),
        timestamp=last_market_time.isoformat()
    )

    # Verify the in-memory chain
    if not ledger.verify():
        raise RuntimeError(
            "Blockchain integrity check failed"
        )

    # Generate a unique filename to preserve old ledgers
    run_id = (
        datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S"
        )
        + "_"
        + uuid4().hex[:8]
    )

    ledger_path = (
        OUTPUT_DIR / f"ledger_v4_{run_id}.jsonl"
    )

    # Existing HashLedger refuses overwriting
    ledger.save_jsonl(ledger_path)

    # Reload from disk and verify again
    loaded_ledger = HashLedger.load_jsonl(
        ledger_path
    )

    if not loaded_ledger.verify():
        raise RuntimeError(
            "Saved blockchain verification failed"
        )

    # Count recorded events
    event_counts = Counter(
        block["event_type"]
        for block in loaded_ledger.blocks
    )

    # Verify that all predictions and trades were recorded
    assert event_counts["PREDICTION"] == len(decisions)

    assert (
        event_counts["STRATEGY_DECISION"]
        == len(decisions)
    )

    assert (
        event_counts["PAPER_TRADE"]
        == 2 * len(trades)
    )

    assert (
        event_counts["STOP_LOSS_TRIGGERED"]
        == metrics["stop_loss_exits"]
    )

    assert (
        event_counts["PORTFOLIO_MARK"]
        == len(trades)
    )

    assert event_counts["REPLAY_SUMMARY"] == 1

    # Add blockchain metadata to results
    metrics["ledger_verified"] = True

    metrics["ledger_events"] = len(
        loaded_ledger.blocks
    )

    metrics["ledger_last_hash"] = (
        loaded_ledger.blocks[-1]["hash"]
    )

    metrics["ledger_file"] = str(
        ledger_path
    )

    # Print verification results
    print("\n===== BLOCKCHAIN VERIFICATION =====")

    print("Valid:", loaded_ledger.verify())

    for event_type, count in sorted(
        event_counts.items()
    ):
        print(f"{event_type}: {count}")

    print("Total blocks:", len(loaded_ledger.blocks))

    print(
        "Last hash:",
        loaded_ledger.blocks[-1]["hash"]
    )

    print("Saved ledger:", ledger_path)

    # ========================================================
    # 12. SAVE RESULTS
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(decisions).to_csv(
        OUTPUT_DIR / "decisions.csv",
        index=False
    )

    trades.to_csv(
        OUTPUT_DIR / "trades.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=2
        )

    print("\n===== REPLAY RESULTS =====")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nResults:", OUTPUT_DIR)
    print("Official capital: NOT affected")


# ============================================================
# 13. MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run_replay()
