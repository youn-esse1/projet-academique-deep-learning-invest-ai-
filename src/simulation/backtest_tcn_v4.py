
# ============================================================
# INVEST AI V4 - MULTI-HORIZON TCN BACKTEST
# ============================================================

# 1. IMPORT LIBRARIES

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 2. CONFIGURATION
# ============================================================

PREDICTIONS_PATH = Path(
    "results/experiments/tcn_intraday_v4/"
    "validation_predictions.csv"
)

RESULTS_DIR = Path(
    "results/experiments/tcn_v4_backtest_val"
)

INITIAL_CAPITAL = 1_000_000.0

HORIZONS = (15, 30, 60)

MAX_ALLOCATION = 0.20
MIN_BUY_PROBABILITY = 0.40

FEE_BPS = 10
SLIPPAGE_BPS = 5


# ============================================================
# 3. LOAD PREDICTIONS
# ============================================================

def load_predictions():

    df = pd.read_csv(PREDICTIONS_PATH)

    df["decision_time"] = pd.to_datetime(
        df["decision_time"], utc=True
    )

    df["entry_time"] = pd.to_datetime(
        df["entry_time"], utc=True
    )

    for minutes in HORIZONS:

        column = f"exit_time_{minutes}m"

        df[column] = pd.to_datetime(
            df[column], utc=True
        )

    df = df.sort_values(
        "entry_time"
    ).reset_index(drop=True)

    return df


# ============================================================
# 4. BACKTEST ONE HORIZON
# ============================================================

def run_backtest(df, minutes):

    cash = INITIAL_CAPITAL

    fee_rate = FEE_BPS / 10000
    slippage_rate = SLIPPAGE_BPS / 10000

    last_exit_time = None

    trades = []
    equity_history = [INITIAL_CAPITAL]

    class_column = f"predicted_class_{minutes}m"
    probability_column = f"prob_buy_{minutes}m"

    exit_time_column = f"exit_time_{minutes}m"
    exit_price_column = f"exit_close_{minutes}m"

    for row in df.itertuples(index=False):

        # 1. No overlapping positions
        if last_exit_time is not None:

            if row.entry_time <= last_exit_time:
                continue

        # 2. Check model prediction
        predicted_class = getattr(
            row, class_column
        )

        buy_probability = getattr(
            row, probability_column
        )

        if predicted_class != 2:
            continue

        if buy_probability < MIN_BUY_PROBABILITY:
            continue

        # 3. Get execution prices and timestamps
        entry_open = float(row.entry_open)

        exit_close = float(
            getattr(row, exit_price_column)
        )

        exit_time = getattr(
            row, exit_time_column
        )

        if row.decision_time > row.entry_time:
            raise ValueError(
                "Prediction uses future information"
            )

        if exit_time <= row.entry_time:
            raise ValueError(
                "Invalid trade timestamps"
            )

        if entry_open <= 0 or exit_close <= 0:
            raise ValueError(
                "Invalid execution price"
            )

        # 4. Apply slippage
        buy_price = entry_open * (
            1 + slippage_rate
        )

        sell_price = exit_close * (
            1 - slippage_rate
        )

        # 5. Position sizing
        budget = cash * MAX_ALLOCATION

        quantity = int(
            budget / (
                buy_price * (1 + fee_rate)
            )
        )

        if quantity <= 0:
            continue

        # 6. Apply transaction fees
        buy_cost = (
            quantity * buy_price
            * (1 + fee_rate)
        )

        sell_proceeds = (
            quantity * sell_price
            * (1 - fee_rate)
        )

        # 7. Calculate P&L
        gross_pnl = (
            quantity
            * (exit_close - entry_open)
        )

        net_pnl = sell_proceeds - buy_cost

        trading_costs = gross_pnl - net_pnl

        cash += net_pnl

        last_exit_time = exit_time
        equity_history.append(cash)

        # 8. Record transaction
        trades.append({
            "entry_time": row.entry_time,
            "exit_time": exit_time,
            "horizon_minutes": minutes,
            "buy_probability": buy_probability,
            "quantity": quantity,
            "entry_open": entry_open,
            "exit_close": exit_close,
            "buy_price": buy_price,
            "sell_price": sell_price,
            "gross_pnl": gross_pnl,
            "trading_costs": trading_costs,
            "net_pnl": net_pnl,
            "equity_after_trade": cash,
        })

    # ========================================================
    # 5. PERFORMANCE METRICS
    # ========================================================

    trades_df = pd.DataFrame(trades)

    equity = np.asarray(
        equity_history,
        dtype=np.float64
    )

    peaks = np.maximum.accumulate(equity)

    drawdown = equity / peaks - 1

    total_return = (
        cash / INITIAL_CAPITAL - 1
    ) * 100

    if not trades_df.empty:

        gross_pnl = trades_df["gross_pnl"].sum()

        trading_costs = (
            trades_df["trading_costs"].sum()
        )

        net_pnl = trades_df["net_pnl"].sum()

        win_rate = (
            (trades_df["net_pnl"] > 0)
            .mean() * 100
        )

    else:

        gross_pnl = 0.0
        trading_costs = 0.0
        net_pnl = 0.0
        win_rate = 0.0

    metrics = {
        "horizon_minutes": minutes,
        "initial_capital": INITIAL_CAPITAL,
        "final_capital": float(cash),
        "total_return_pct": float(total_return),
        "completed_trades": len(trades_df),
        "gross_pnl": float(gross_pnl),
        "trading_costs": float(trading_costs),
        "net_pnl": float(net_pnl),
        "win_rate_pct": float(win_rate),
        "closed_trade_max_drawdown_pct": float(
            drawdown.min() * 100
        ),
    }

    return metrics, trades_df


# ============================================================
# 6. MAIN FUNCTION
# ============================================================

def main():

    df = load_predictions()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_metrics = []

    print("\n========== INVEST AI V4 BACKTEST ==========")

    print("Dataset: VALIDATION")
    print("Model: TCN Multi-Horizon")
    print("Initial capital:", INITIAL_CAPITAL)

    for minutes in HORIZONS:

        metrics, trades = run_backtest(
            df, minutes
        )

        all_metrics.append(metrics)

        trades.to_csv(
            RESULTS_DIR / f"trades_{minutes}m.csv",
            index=False
        )

        print(f"\n--- HORIZON {minutes} MIN ---")

        print(
            "Final capital:",
            round(metrics["final_capital"], 2)
        )

        print(
            "Total return:",
            f"{metrics['total_return_pct']:.4f}%"
        )

        print(
            "Completed trades:",
            metrics["completed_trades"]
        )

        print(
            "Gross P&L:",
            round(metrics["gross_pnl"], 2)
        )

        print(
            "Trading costs:",
            round(metrics["trading_costs"], 2)
        )

        print(
            "Net P&L:",
            round(metrics["net_pnl"], 2)
        )

        print(
            "Win rate:",
            f"{metrics['win_rate_pct']:.2f}%"
        )

        print(
            "Closed-trade drawdown:",
            f"{metrics['closed_trade_max_drawdown_pct']:.2f}%"
        )

    # ========================================================
    # 7. SAVE COMPARISON
    # ========================================================

    pd.DataFrame(all_metrics).to_csv(
        RESULTS_DIR / "comparison.csv",
        index=False
    )

    with open(
        RESULTS_DIR / "metrics.json", "w"
    ) as file:

        json.dump(
            all_metrics,
            file,
            indent=2
        )

    print("\nResults saved:", RESULTS_DIR)
    print("Independent TEST: not evaluated")
    print("Official capital: NOT affected")


# ============================================================
# 8. MAIN
# ============================================================

if __name__ == "__main__":
    main()

# ============================================================
# INVEST AI V4 - MULTI-HORIZON TCN BACKTEST
# ============================================================

# 1. IMPORT LIBRARIES

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 2. CONFIGURATION
# ============================================================

PREDICTIONS_PATH = Path(
    "results/experiments/tcn_intraday_v4/"
    "validation_predictions.csv"
)

RESULTS_DIR = Path(
    "results/experiments/tcn_v4_backtest_val"
)

INITIAL_CAPITAL = 1_000_000.0

HORIZONS = (15, 30, 60)

MAX_ALLOCATION = 0.20
MIN_BUY_PROBABILITY = 0.40

FEE_BPS = 10
SLIPPAGE_BPS = 5


# ============================================================
# 3. LOAD PREDICTIONS
# ============================================================

def load_predictions():

    df = pd.read_csv(PREDICTIONS_PATH)

    df["decision_time"] = pd.to_datetime(
        df["decision_time"], utc=True
    )

    df["entry_time"] = pd.to_datetime(
        df["entry_time"], utc=True
    )

    for minutes in HORIZONS:

        column = f"exit_time_{minutes}m"

        df[column] = pd.to_datetime(
            df[column], utc=True
        )

    df = df.sort_values(
        "entry_time"
    ).reset_index(drop=True)

    return df


# ============================================================
# 4. BACKTEST ONE HORIZON
# ============================================================

def run_backtest(df, minutes):

    cash = INITIAL_CAPITAL

    fee_rate = FEE_BPS / 10000
    slippage_rate = SLIPPAGE_BPS / 10000

    last_exit_time = None

    trades = []
    equity_history = [INITIAL_CAPITAL]

    class_column = f"predicted_class_{minutes}m"
    probability_column = f"prob_buy_{minutes}m"

    exit_time_column = f"exit_time_{minutes}m"
    exit_price_column = f"exit_close_{minutes}m"

    for row in df.itertuples(index=False):

        # 1. No overlapping positions
        if last_exit_time is not None:

            if row.entry_time <= last_exit_time:
                continue

        # 2. Check model prediction
        predicted_class = getattr(
            row, class_column
        )

        buy_probability = getattr(
            row, probability_column
        )

        if predicted_class != 2:
            continue

        if buy_probability < MIN_BUY_PROBABILITY:
            continue

        # 3. Get execution prices and timestamps
        entry_open = float(row.entry_open)

        exit_close = float(
            getattr(row, exit_price_column)
        )

        exit_time = getattr(
            row, exit_time_column
        )

        if row.decision_time > row.entry_time:
            raise ValueError(
                "Prediction uses future information"
            )

        if exit_time <= row.entry_time:
            raise ValueError(
                "Invalid trade timestamps"
            )

        if entry_open <= 0 or exit_close <= 0:
            raise ValueError(
                "Invalid execution price"
            )

        # 4. Apply slippage
        buy_price = entry_open * (
            1 + slippage_rate
        )

        sell_price = exit_close * (
            1 - slippage_rate
        )

        # 5. Position sizing
        budget = cash * MAX_ALLOCATION

        quantity = int(
            budget / (
                buy_price * (1 + fee_rate)
            )
        )

        if quantity <= 0:
            continue

        # 6. Apply transaction fees
        buy_cost = (
            quantity * buy_price
            * (1 + fee_rate)
        )

        sell_proceeds = (
            quantity * sell_price
            * (1 - fee_rate)
        )

        # 7. Calculate P&L
        gross_pnl = (
            quantity
            * (exit_close - entry_open)
        )

        net_pnl = sell_proceeds - buy_cost

        trading_costs = gross_pnl - net_pnl

        cash += net_pnl

        last_exit_time = exit_time
        equity_history.append(cash)

        # 8. Record transaction
        trades.append({
            "entry_time": row.entry_time,
            "exit_time": exit_time,
            "horizon_minutes": minutes,
            "buy_probability": buy_probability,
            "quantity": quantity,
            "entry_open": entry_open,
            "exit_close": exit_close,
            "buy_price": buy_price,
            "sell_price": sell_price,
            "gross_pnl": gross_pnl,
            "trading_costs": trading_costs,
            "net_pnl": net_pnl,
            "equity_after_trade": cash,
        })

    # ========================================================
    # 5. PERFORMANCE METRICS
    # ========================================================

    trades_df = pd.DataFrame(trades)

    equity = np.asarray(
        equity_history,
        dtype=np.float64
    )

    peaks = np.maximum.accumulate(equity)

    drawdown = equity / peaks - 1

    total_return = (
        cash / INITIAL_CAPITAL - 1
    ) * 100

    if not trades_df.empty:

        gross_pnl = trades_df["gross_pnl"].sum()

        trading_costs = (
            trades_df["trading_costs"].sum()
        )

        net_pnl = trades_df["net_pnl"].sum()

        win_rate = (
            (trades_df["net_pnl"] > 0)
            .mean() * 100
        )

    else:

        gross_pnl = 0.0
        trading_costs = 0.0
        net_pnl = 0.0
        win_rate = 0.0

    metrics = {
        "horizon_minutes": minutes,
        "initial_capital": INITIAL_CAPITAL,
        "final_capital": float(cash),
        "total_return_pct": float(total_return),
        "completed_trades": len(trades_df),
        "gross_pnl": float(gross_pnl),
        "trading_costs": float(trading_costs),
        "net_pnl": float(net_pnl),
        "win_rate_pct": float(win_rate),
        "closed_trade_max_drawdown_pct": float(
            drawdown.min() * 100
        ),
    }

    return metrics, trades_df


# ============================================================
# 6. MAIN FUNCTION
# ============================================================

def main():

    df = load_predictions()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_metrics = []

    print("\n========== INVEST AI V4 BACKTEST ==========")

    print("Dataset: VALIDATION")
    print("Model: TCN Multi-Horizon")
    print("Initial capital:", INITIAL_CAPITAL)

    for minutes in HORIZONS:

        metrics, trades = run_backtest(
            df, minutes
        )

        all_metrics.append(metrics)

        trades.to_csv(
            RESULTS_DIR / f"trades_{minutes}m.csv",
            index=False
        )

        print(f"\n--- HORIZON {minutes} MIN ---")

        print(
            "Final capital:",
            round(metrics["final_capital"], 2)
        )

        print(
            "Total return:",
            f"{metrics['total_return_pct']:.4f}%"
        )

        print(
            "Completed trades:",
            metrics["completed_trades"]
        )

        print(
            "Gross P&L:",
            round(metrics["gross_pnl"], 2)
        )

        print(
            "Trading costs:",
            round(metrics["trading_costs"], 2)
        )

        print(
            "Net P&L:",
            round(metrics["net_pnl"], 2)
        )

        print(
            "Win rate:",
            f"{metrics['win_rate_pct']:.2f}%"
        )

        print(
            "Closed-trade drawdown:",
            f"{metrics['closed_trade_max_drawdown_pct']:.2f}%"
        )

    # ========================================================
    # 7. SAVE COMPARISON
    # ========================================================

    pd.DataFrame(all_metrics).to_csv(
        RESULTS_DIR / "comparison.csv",
        index=False
    )

    with open(
        RESULTS_DIR / "metrics.json", "w"
    ) as file:

        json.dump(
            all_metrics,
            file,
            indent=2
        )

    print("\nResults saved:", RESULTS_DIR)
    print("Independent TEST: not evaluated")
    print("Official capital: NOT affected")


# ============================================================
# 8. MAIN
# ============================================================

if __name__ == "__main__":
    main()
