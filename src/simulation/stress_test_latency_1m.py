
# ============================================================
# INVEST AI V4 - 1 MINUTE LATENCY STRESS TEST
# ============================================================

# 1. IMPORTS

from pathlib import Path

import pandas as pd


# ============================================================
# 2. CONFIGURATION
# ============================================================

TRADES_PATH = Path(
    "results/experiments/tcn_v4_backtest_val/"
    "trades_15m.csv"
)

DATA_PATH = Path(
    "data/raw/intel_1m_tcn_v4_validation.csv"
)

OUTPUT_DIR = Path(
    "results/experiments/tcn_v4_latency_1m"
)

INITIAL_CAPITAL = 1_000_000.0

ALLOCATION = 0.20

FEE_RATE = 10 / 10000
SLIPPAGE_RATE = 5 / 10000

DELAYS = [0, 1, 2, 5]


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_data():

    trades = pd.read_csv(TRADES_PATH)

    trades["entry_time"] = pd.to_datetime(
        trades["entry_time"], utc=True
    )

    trades["exit_time"] = pd.to_datetime(
        trades["exit_time"], utc=True
    )

    trades = trades.sort_values(
        "entry_time"
    ).reset_index(drop=True)

    bars = pd.read_csv(DATA_PATH)

    bars["Datetime"] = pd.to_datetime(
        bars["Datetime"], utc=True
    )

    if bars["Datetime"].duplicated().any():
        raise ValueError("Duplicate 1-minute timestamps")

    bars = (
        bars.sort_values("Datetime")
        .set_index("Datetime")
    )

    return trades, bars


# ============================================================
# 4. SIMULATE ONE DELAY
# ============================================================

def simulate_delay(trades, bars, delay_minutes):

    capital = INITIAL_CAPITAL

    results = []

    skipped = 0

    last_exit_time = None

    for trade in trades.itertuples(index=False):

        delayed_entry = (
            trade.entry_time
            + pd.Timedelta(minutes=delay_minutes)
        )

        # Entry must precede the original exit
        if delayed_entry >= trade.exit_time:
            skipped += 1
            continue

        # Avoid overlapping positions
        if (
            last_exit_time is not None
            and delayed_entry < last_exit_time
        ):
            skipped += 1
            continue

        # Use the final 1-minute candle of the exit
        exit_bar_time = (
            trade.exit_time
            - pd.Timedelta(minutes=1)
        )

        if delayed_entry not in bars.index:
            skipped += 1
            continue

        if exit_bar_time not in bars.index:
            raise ValueError(
                f"Missing exit candle: {exit_bar_time}"
            )

        # ----------------------------------------------------
        # 5. EXECUTION PRICES
        # ----------------------------------------------------

        raw_buy = float(
            bars.at[delayed_entry, "Open"]
        )

        raw_sell = float(
            bars.at[exit_bar_time, "Close"]
        )

        if raw_buy <= 0 or raw_sell <= 0:
            raise ValueError("Invalid execution price")

        buy_price = raw_buy * (
            1 + SLIPPAGE_RATE
        )

        sell_price = raw_sell * (
            1 - SLIPPAGE_RATE
        )

        # ----------------------------------------------------
        # 6. POSITION SIZING
        # ----------------------------------------------------

        budget = capital * ALLOCATION

        quantity = int(
            budget / (
                buy_price * (1 + FEE_RATE)
            )
        )

        if quantity <= 0:
            skipped += 1
            continue

        # ----------------------------------------------------
        # 7. CALCULATE P&L
        # ----------------------------------------------------

        buy_cost = (
            quantity * buy_price
            * (1 + FEE_RATE)
        )

        sell_proceeds = (
            quantity * sell_price
            * (1 - FEE_RATE)
        )

        gross_pnl = (
            quantity * (raw_sell - raw_buy)
        )

        net_pnl = sell_proceeds - buy_cost

        trading_costs = gross_pnl - net_pnl

        capital += net_pnl

        last_exit_time = trade.exit_time

        results.append({
            "original_entry_time": trade.entry_time,
            "actual_entry_time": delayed_entry,
            "exit_time": trade.exit_time,
            "delay_minutes": delay_minutes,
            "quantity": quantity,
            "entry_price": raw_buy,
            "exit_price": raw_sell,
            "gross_pnl": gross_pnl,
            "trading_costs": trading_costs,
            "net_pnl": net_pnl,
            "capital_after_trade": capital,
        })

    # --------------------------------------------------------
    # 8. PERFORMANCE METRICS
    # --------------------------------------------------------

    df = pd.DataFrame(results)

    net_profit = capital - INITIAL_CAPITAL

    if not df.empty:

        win_rate = (
            (df["net_pnl"] > 0).mean() * 100
        )

        gross_profit = df["gross_pnl"].sum()

        total_costs = df["trading_costs"].sum()

    else:

        win_rate = 0.0
        gross_profit = 0.0
        total_costs = 0.0

    metrics = {
        "delay_minutes": delay_minutes,
        "completed_trades": len(df),
        "skipped_trades": skipped,
        "final_capital": capital,
        "gross_pnl": gross_profit,
        "trading_costs": total_costs,
        "net_pnl": net_profit,
        "return_pct": (
            net_profit / INITIAL_CAPITAL * 100
        ),
        "win_rate_pct": win_rate,
    }

    return metrics, df


# ============================================================
# 9. MAIN
# ============================================================

def main():

    trades, bars = load_data()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n========== TCN V4 LATENCY TEST ==========")

    print("Original trades:", len(trades))
    print("1-minute candles:", len(bars))

    summaries = []

    for delay in DELAYS:

        metrics, results = simulate_delay(
            trades, bars, delay
        )

        summaries.append(metrics)

        results.to_csv(
            OUTPUT_DIR / f"trades_delay_{delay}m.csv",
            index=False
        )

        print(f"\n--- DELAY: {delay} MIN ---")

        print(
            "Completed trades:",
            metrics["completed_trades"]
        )

        print(
            "Skipped trades:",
            metrics["skipped_trades"]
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
            "Total return:",
            f"{metrics['return_pct']:.4f}%"
        )

        print(
            "Win rate:",
            f"{metrics['win_rate_pct']:.2f}%"
        )

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        OUTPUT_DIR / "latency_comparison.csv",
        index=False
    )

    print("\n========== COMPARISON ==========")

    print(
        summary[
            [
                "delay_minutes",
                "completed_trades",
                "net_pnl",
                "return_pct",
            ]
        ].to_string(index=False)
    )

    print("\nResults saved:", OUTPUT_DIR)
    print("Official capital: NOT affected")


if __name__ == "__main__":
    main()
