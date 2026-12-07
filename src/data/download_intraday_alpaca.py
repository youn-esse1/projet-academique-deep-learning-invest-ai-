
# ============================================================
# INVEST AI - DOWNLOAD HISTORICAL INTRADAY DATA FROM ALPACA
# ============================================================

# 1. IMPORT LIBRARIES

import os
from pathlib import Path
from datetime import datetime, time, timezone

import pandas as pd
from dotenv import load_dotenv

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed, Adjustment


# ============================================================
# 2. CONFIGURATION
# ============================================================

TICKER = "INTC"

START = datetime(2024, 11, 1, tzinfo=timezone.utc)
END = datetime(2026, 11, 26, tzinfo=timezone.utc)

OUTPUT_PATH = Path("data/raw/intel_5m_alpaca_sip.csv")


# ============================================================
# 3. DOWNLOAD DATA
# ============================================================

def download_data():

    # Load credentials from .env
    load_dotenv()

    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")

    if not api_key or not secret_key:
        raise ValueError("Alpaca API credentials are missing!")

    # Initialize Alpaca client
    client = StockHistoricalDataClient(
        api_key=api_key,
        secret_key=secret_key
    )

    # Request historical 5-minute candles
    request = StockBarsRequest(
        symbol_or_symbols=TICKER,
        timeframe=TimeFrame(5, TimeFrameUnit.Minute),
        start=START,
        end=END,
        feed=DataFeed.SIP,
        adjustment=Adjustment.ALL
    )

    print("Downloading Intel intraday data...")

    bars = client.get_stock_bars(request)

    df = bars.df.reset_index()

    if df.empty:
        raise ValueError("No historical data returned!")

    # ========================================================
    # 4. CLEAN AND FORMAT DATA
    # ========================================================

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True
    )

    # Convert to New York timezone
    ny_time = (
        df["timestamp"]
        .dt.tz_convert("America/New_York")
        .dt.time
    )

    # Keep regular market hours only
    df = df.loc[
        (ny_time >= time(9, 30)) &
        (ny_time < time(16, 0))
    ].copy()

    # Rename columns
    df = df.rename(columns={
        "timestamp": "Datetime",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume"
    })

    df = df[
        ["Datetime", "Open", "High", "Low", "Close", "Volume"]
    ]

    df = (
        df.dropna()
        .drop_duplicates(subset=["Datetime"])
        .sort_values("Datetime")
        .reset_index(drop=True)
    )

    if df.empty:
        raise ValueError("No regular-session candles found!")

    # ========================================================
    # 5. SAVE DATA
    # ========================================================

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_PATH, index=False)

    print("\n========== DOWNLOAD RESULTS ==========")
    print("Dataset shape:", df.shape)
    print("First date:", df["Datetime"].min())
    print("Last date:", df["Datetime"].max())
    print("Trading sessions:", (
        df["Datetime"]
        .dt.tz_convert("America/New_York")
        .dt.date.nunique()
    ))
    print("Missing values:", df.isna().sum().sum())
    print("Saved to:", OUTPUT_PATH)


# ============================================================
# 6. MAIN
# ============================================================

if __name__ == "__main__":
    download_data()
