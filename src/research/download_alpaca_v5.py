
import os
from pathlib import Path

import numpy as np
import pandas as pd

from dotenv import load_dotenv

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed, Adjustment


# 1. Configuration

load_dotenv()

SYMBOL = "INTC"

START = "2024-11-01"
END_EXCLUSIVE = "2026-11-26"

TIMEZONE = "America/New_York"

REFERENCE = Path("data/raw/intel_5m_alpaca_sip.csv")

OUTPUT = Path("data/raw/intel_1m_alpaca_sip_v5.csv")

RAW_CACHE = Path("data/raw/snapshots/intel_1m_alpaca_v5_raw.csv")


# 2. Initialize Alpaca client

def create_client():

    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")

    if not api_key or not secret_key:
        raise ValueError("Missing Alpaca credentials")

    return StockHistoricalDataClient(
        api_key=api_key,
        secret_key=secret_key
    )


# 3. Download historical data

def download_data(client):

    months = pd.date_range(
        start=START,
        end=END_EXCLUSIVE,
        freq="MS",
        tz=TIMEZONE
    )

    final_end = pd.Timestamp(
        END_EXCLUSIVE,
        tz=TIMEZONE
    )

    frames = []

    for start in months:

        end = min(
            start + pd.offsets.MonthBegin(1),
            final_end
        )

        request = StockBarsRequest(
            symbol_or_symbols=SYMBOL,
            timeframe=TimeFrame.Minute,
            start=start.to_pydatetime(),
            end=(end - pd.Timedelta(seconds=1)).to_pydatetime(),
            feed=DataFeed.SIP,
            adjustment=Adjustment.RAW
        )

        bars = client.get_stock_bars(request).df

        if bars.empty:
            raise ValueError(f"No data for {start:%Y-%m}")

        bars = bars.reset_index()

        frames.append(bars)

        print(
            f"{start:%Y-%m}: "
            f"{len(bars):,} candles downloaded",
            flush=True
        )

    return pd.concat(frames, ignore_index=True)


# 4. Clean and align data

def prepare_data(df):

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True
    )

    df = df.sort_values("timestamp").reset_index(drop=True)

    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps detected")

    if not df["symbol"].eq(SYMBOL).all():
        raise ValueError("Unexpected symbol")

    # Existing V4 5-minute data
    reference = pd.read_csv(REFERENCE)

    reference.columns = reference.columns.str.lower().str.strip()
    reference = reference.rename(columns={"datetime": "timestamp"})

    reference["timestamp"] = pd.to_datetime(
        reference["timestamp"],
        utc=True
    )

    if reference["timestamp"].duplicated().any():
        raise ValueError("Duplicate reference timestamps")

    # Keep minutes corresponding to existing 5m candles
    mask = df["timestamp"].dt.floor("5min").isin(
        reference["timestamp"]
    )

    df = df.loc[mask].reset_index(drop=True)

    if df.empty:
        raise ValueError("No matching historical data")

    return df, reference


# 5. Verify dataset

def verify_data(df, reference):

    columns = ["open", "high", "low", "close", "volume"]

    assert np.isfinite(df[columns].to_numpy()).all()

    assert (df[["open", "high", "low", "close"]] > 0).all().all()

    assert (df["volume"] >= 0).all()

    assert df["timestamp"].is_monotonic_increasing

    assert not df["timestamp"].duplicated().any()

    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()

    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()

    sessions = df["timestamp"].dt.tz_convert(TIMEZONE).dt.date

    print("\n========== V5 DATA REPORT ==========")

    print("Symbol:", SYMBOL)
    print("Timeframe: 1 minute")
    print("Feed: SIP")
    print("Total candles:", len(df))
    print("Trading sessions:", sessions.nunique())
    print("First timestamp:", df["timestamp"].min())
    print("Last timestamp:", df["timestamp"].max())
    print("Missing values:", df.isna().sum().sum())
    print("Duplicates:", df["timestamp"].duplicated().sum())

    print("\nCandles per session:")
    print(df.groupby(sessions).size().describe())

    # Compare 1m and existing 5m prices

    minute_prices = df.set_index("timestamp")

    expected_open = minute_prices["open"].reindex(
        reference["timestamp"]
    ).to_numpy()

    expected_close = minute_prices["close"].reindex(
        reference["timestamp"] + pd.Timedelta(minutes=4)
    ).to_numpy()

    open_diff = np.abs(
        expected_open - reference["open"].to_numpy()
    )

    close_diff = np.abs(
        expected_close - reference["close"].to_numpy()
    )

    print("\n========== ALIGNMENT REPORT ==========")

    print("Missing 1m entry references:", np.isnan(open_diff).sum())
    print("Missing 1m exit references:", np.isnan(close_diff).sum())

    print("Maximum open difference:", np.nanmax(open_diff))
    print("Maximum close difference:", np.nanmax(close_diff))

    print("Open mismatches:", (open_diff > 1e-6).sum())
    print("Close mismatches:", (close_diff > 1e-6).sum())

    print("\nBasic data verification passed.")


# 6. Main

if __name__ == "__main__":

    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} already exists")

    if RAW_CACHE.exists():

        print("Loading previously downloaded data...")

        data = pd.read_csv(RAW_CACHE)

    else:

        client = create_client()

        data = download_data(client)

        RAW_CACHE.parent.mkdir(parents=True, exist_ok=True)

        data.to_csv(RAW_CACHE, index=False, mode="x")

        print(f"Raw data saved to: {RAW_CACHE}")

    data, reference = prepare_data(data)

    verify_data(data, reference)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    data.to_csv(OUTPUT, index=False, mode="x")

    print(f"\nDataset saved to: {OUTPUT}")