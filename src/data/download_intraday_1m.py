
# ============================================================
# INVEST AI V4 - DOWNLOAD 1-MINUTE ALPACA BARS
# ============================================================

# 1. IMPORTS

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from alpaca.data.historical import (
    StockHistoricalDataClient
)
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed, Adjustment


# ============================================================
# 2. CONFIGURATION
# ============================================================

load_dotenv()

API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

TRADES_PATH = Path(
    "results/experiments/tcn_v4_backtest_val/"
    "trades_15m.csv"
)

OUTPUT_PATH = Path(
    "data/raw/intel_1m_tcn_v4_validation.csv"
)

SYMBOL = "INTC"

# Match the adjustment used in the original 5m data.
# We will verify price consistency below.
PRICE_ADJUSTMENT = Adjustment.ALL


# ============================================================
# 3. LOAD TRANSACTIONS
# ============================================================

def load_trade_dates():

    trades = pd.read_csv(TRADES_PATH)

    trades["entry_time"] = pd.to_datetime(
        trades["entry_time"], utc=True
    )

    trades["exit_time"] = pd.to_datetime(
        trades["exit_time"], utc=True
    )

    ny_dates = (
        trades["entry_time"]
        .dt.tz_convert("America/New_York")
        .dt.strftime("%Y-%m-%d")
    )

    sessions = sorted(ny_dates.unique())

    return trades, sessions


# ============================================================
# 4. DOWNLOAD ONE-MINUTE DATA
# ============================================================

def download_data(sessions):

    if not API_KEY or not SECRET_KEY:
        raise ValueError(
            "Missing Alpaca API credentials in .env"
        )

    client = StockHistoricalDataClient(
        API_KEY, SECRET_KEY
    )

    all_bars = []

    for session in sessions:

        print(f"Downloading: {session}")

        start = pd.Timestamp(
            f"{session} 09:30",
            tz="America/New_York"
        )

        end = pd.Timestamp(
            f"{session} 16:00",
            tz="America/New_York"
        )

        request = StockBarsRequest(
            symbol_or_symbols=SYMBOL,
            timeframe=TimeFrame.Minute,
            start=start.to_pydatetime(),
            end=end.to_pydatetime(),
            feed=DataFeed.SIP,
            adjustment=PRICE_ADJUSTMENT,
        )

        response = client.get_stock_bars(request)

        bars = response.df.reset_index()

        if bars.empty:
            raise ValueError(
                f"No 1-minute data for {session}"
            )

        bars = bars[
            [
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
            ]
        ].copy()

        bars = bars.rename(columns={
            "timestamp": "Datetime",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        })

        bars["Datetime"] = pd.to_datetime(
            bars["Datetime"], utc=True
        )

        all_bars.append(bars)

        print("Bars:", len(bars))

    df = pd.concat(
        all_bars, ignore_index=True
    )

    df = (
        df.sort_values("Datetime")
        .drop_duplicates("Datetime")
        .reset_index(drop=True)
    )

    return df


# ============================================================
# 5. VERIFY PRICES AGAINST ORIGINAL 5M TRADES
# ============================================================

def verify_prices(df, trades):

    minute_bars = df.set_index("Datetime")

    entry_differences = []
    exit_differences = []

    for trade in trades.itertuples(index=False):

        entry_time = trade.entry_time

        # Exit time is the end of the final candle.
        # Example: 17:05 exit uses 17:04 1m close.
        exit_bar_time = (
            trade.exit_time
            - pd.Timedelta(minutes=1)
        )

        if entry_time not in minute_bars.index:
            raise ValueError(
                f"Missing entry bar: {entry_time}"
            )

        if exit_bar_time not in minute_bars.index:
            raise ValueError(
                f"Missing exit bar: {exit_bar_time}"
            )

        minute_entry = float(
            minute_bars.loc[entry_time, "Open"]
        )

        minute_exit = float(
            minute_bars.loc[exit_bar_time, "Close"]
        )

        entry_differences.append(
            abs(minute_entry - trade.entry_open)
        )

        exit_differences.append(
            abs(minute_exit - trade.exit_close)
        )

    max_entry_difference = max(entry_differences)
    max_exit_difference = max(exit_differences)

    print("\n===== PRICE VERIFICATION =====")

    print(
        "Max entry-price difference:",
        round(max_entry_difference, 6),
        "USD"
    )

    print(
        "Max exit-price difference:",
        round(max_exit_difference, 6),
        "USD"
    )

    # Small discrepancies can occur due to data aggregation.
    if (
        max_entry_difference > 0.05
        or max_exit_difference > 0.05
    ):
        raise ValueError(
            "1m and 5m prices do not match sufficiently. "
            "Check Alpaca adjustment settings before backtesting."
        )

    print("Price consistency check: PASSED")


# ============================================================
# 6. MAIN
# ============================================================

def main():

    trades, sessions = load_trade_dates()

    print("Transactions:", len(trades))
    print("Trading sessions:", len(sessions))

    df = download_data(sessions)

    print("\n========== DATASET ==========")

    print("Shape:", df.shape)
    print("First date:", df["Datetime"].min())
    print("Last date:", df["Datetime"].max())

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nSaved to:", OUTPUT_PATH)

    verify_prices(df, trades)


# ============================================================
# 7. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
