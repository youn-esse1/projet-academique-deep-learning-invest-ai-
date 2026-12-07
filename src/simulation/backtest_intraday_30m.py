
# ============================================================
# INVEST AI - LIGHTGBM INTRADAY VALIDATION BACKTEST
# ============================================================

# 1. IMPORTS

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.prepare_intraday_30m import (
    load_data,
    create_features,
    FEATURES,
    WINDOW_SIZE,
    HORIZON_BARS,
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/processed/intel_intraday_30m_alpaca.npz"
)

SIGNALS_PATH = Path(
    "results/experiments/lightgbm_intraday_30m/"
    "validation_predictions.csv"
)

RESULTS_DIR = Path(
    "results/experiments/lightgbm_30m_backtest_val_threshold_040"
)

INITIAL_CAPITAL = 1_000_000.0

MAX_ALLOCATION = 0.20
MIN_BUY_PROBABILITY = 0.40

FEE_BPS = 10
SLIPPAGE_BPS = 5


# ============================================================
# 3. RECONSTRUCT VALIDATION EXECUTION TIMES
# ============================================================

def get_validation_metadata():

    with np.load(DATA_PATH, allow_pickle=False) as data:
        validation_days = set(data["val_days"].tolist())
        expected_targets = data["y_val"].copy()

    df = create_features(load_data())

    records = []

    for session, group in df.groupby("session", sort=True):

        if session not in validation_days:
            continue

        group = group.reset_index(drop=True)

        for i in range(
            WINDOW_SIZE - 1,
            len(group) - HORIZON_BARS
        ):

            window = group.loc[
                i - WINDOW_SIZE + 1:i,
                FEATURES
            ].to_numpy(dtype=np.float32)

            target = group.loc[i, "target"]

            if not np.isfinite(window).all():
                continue

            if not np.isfinite(target):
                continue

            times = group.loc[
                i - WINDOW_SIZE + 1:
                i + HORIZON_BARS,
                "Datetime"
            ]

            if not times.diff().dropna().eq(
                pd.Timedelta(minutes=5)
            ).all():
                continue

            records.append({
                "session": session,
                "decision_time": group.loc[i, "Datetime"],
                "entry_time": group.loc[i + 1, "Datetime"],
                "exit_time": group.loc[
                    i + HORIZON_BARS, "Datetime"
                ],
                "entry_open": float(
                    group.loc[i + 1, "Open"]
                ),
                "exit_close": float(
                    group.loc[i + HORIZON_BARS, "Close"]
                ),
                "target_return": float(target),
            })

    metadata = pd.DataFrame(records)

    if len(metadata) != len(expected_targets):
        raise ValueError(
            "Metadata and validation targets are not aligned"
        )

    np.testing.assert_allclose(
        metadata["target_return"].to_numpy(),
        expected_targets,
        rtol=1e-5,
        atol=1e-6,
    )

    return metadata


# ============================================================
# 4. LOAD SIGNALS
# ============================================================

def load_signals():

    metadata = get_validation_metadata()
    signals = pd.read_csv(SIGNALS_PATH)

    if len(metadata) != len(signals):
        raise ValueError(
            "Predictions and market data lengths differ"
        )

    return pd.concat(
        [
            metadata.reset_index(drop=True),
            signals.reset_index(drop=True)
        ],
        axis=1
    )


# ============================================================
# 5. RUN BACKTEST
# ============================================================

def main():

    data = load_signals()

    cash = INITIAL_CAPITAL
    last_exit_time = None

    fee_rate = FEE_BPS / 10000
    slippage_rate = SLIPPAGE_BPS / 10000

    trades = []
    equity_values = [INITIAL_CAPITAL]

    for row in data.itertuples(index=False):

        # No overlapping positions
        if (
            last_exit_time is not None
            and row.decision_time < last_exit_time
        ):
            continue

        # Long-only: only confident BUY predictions
        if row.predicted_class != 2:
            continue

        if row.prob_buy < MIN_BUY_PROBABILITY:
            continue

        # Buy at next candle Open
        buy_price = row.entry_open * (
            1 + slippage_rate
        )

        # Sell at the close of the sixth future candle
        sell_price = row.exit_close * (
            1 - slippage_rate
        )

        budget = cash * MAX_ALLOCATION

        quantity = int(
            budget / (buy_price * (1 + fee_rate))
        )

        if quantity <= 0:
            continue

        cash_before = cash

        # Include transaction fees
        buy_cost = (
            quantity * buy_price * (1 + fee_rate)
        )

        sell_proceeds = (
            quantity * sell_price * (1 - fee_rate)
        )

        cash = (
            cash_before - buy_cost + sell_proceeds
        )

        pnl = cash - cash_before

        trades.append({
            "entry_time": row.entry_time,
            "exit_time": row.exit_time,
            "quantity": quantity,
            "buy_price": buy_price,
            "sell_price": sell_price,
            "buy_probability": row.prob_buy,
            "pnl": pnl,
            "equity_after_trade": cash,
        })

        equity_values.append(cash)
        last_exit_time = row.exit_time

    # ========================================================
    # 6. RESULTS
    # ========================================================

    trades_df = pd.DataFrame(trades)

    equity = np.array(equity_values)

    peaks = np.maximum.accumulate(equity)

    # Drawdown measured at trade exits only
    closed_drawdown = (
        (equity / peaks - 1).min() * 100
    )

    total_return = (
        (cash / INITIAL_CAPITAL - 1) * 100
    )

    print("\n========== INTRADAY BACKTEST ==========")

    print("Model: LightGBM")
    print("Dataset: Validation only")
    print("Initial capital:", INITIAL_CAPITAL)
    print("Final capital:", round(cash, 2))

    print(
        f"Total return: {total_return:.2f}%"
    )

    print("Completed trades:", len(trades_df))

    print(
        f"Closed-trade drawdown: "
        f"{closed_drawdown:.2f}%"
    )

    if not trades_df.empty:

        win_rate = (
            (trades_df["pnl"] > 0).mean() * 100
        )

        print(f"Win rate: {win_rate:.2f}%")

        print(
            "Total trade P&L:",
            round(trades_df["pnl"].sum(), 2)
        )

    # ========================================================
    # 7. SAVE RESULTS
    # ========================================================

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    trades_df.to_csv(
        RESULTS_DIR / "trades.csv",
        index=False
    )

    print("\nResults saved to:", RESULTS_DIR)
    print("Official capital: NOT affected")
    print("Independent test: NOT evaluated")


# ============================================================
# 8. MAIN
# ============================================================

if __name__ == "__main__":
    main()
