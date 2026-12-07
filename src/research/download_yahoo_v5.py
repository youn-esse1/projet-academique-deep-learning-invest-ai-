
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import pandas_market_calendars as mcal


# 1. Configuration

SYMBOL = "INTC"

START = "2000-01-01"
END_EXCLUSIVE = "2026-11-26"

TIMEZONE = "America/New_York"

ALPACA = Path("data/processed/intel_5m_regular_v5.csv")

OUTPUT = Path("data/raw/intel_daily_yahoo_v5.csv")


# 2. Download Yahoo Finance data

def download_data():

    ticker = yf.Ticker(SYMBOL)

    df = ticker.history(
        start=START,
        end=END_EXCLUSIVE,
        interval="1d",
        auto_adjust=False,
        actions=True
    )

    if df.empty:
        raise ValueError("Yahoo Finance returned no data")

    df.columns = (
        df.columns.str.lower()
        .str.strip()
        .str.replace(" ", "_")
    )

    if df.index.tz is not None:
        df.index = (
            df.index.tz_convert(TIMEZONE)
            .tz_localize(None)
        )

    df.index = df.index.normalize()
    df.index.name = "date"

    return df.sort_index()


# 3. Verify daily data

def verify_data(df):

    required = [
        "open", "high", "low",
        "close", "adj_close", "volume",
        "dividends", "stock_splits"
    ]

    assert set(required).issubset(df.columns)

    assert not df.index.has_duplicates

    assert df.index.is_monotonic_increasing

    assert np.isfinite(df[required].to_numpy()).all()

    assert (
        df[["open", "high", "low", "close"]] > 0
    ).all().all()

    assert (df["volume"] >= 0).all()

    assert df.index.max() < pd.Timestamp(END_EXCLUSIVE)

    print("\n========== YAHOO DATA REPORT ==========")

    print("Symbol:", SYMBOL)
    print("Total daily candles:", len(df))
    print("First date:", df.index.min())
    print("Last date:", df.index.max())
    print("Missing values:", df.isna().sum().sum())
    print("Duplicates:", df.index.duplicated().sum())
    print("Dividend events:", (df["dividends"] != 0).sum())
    print("Stock splits:", (df["stock_splits"] != 0).sum())


# 4. Verify calendar coverage and provider alignment

def verify_alignment(daily):

    intraday = pd.read_csv(ALPACA)

    timestamps = pd.to_datetime(
        intraday["timestamp"],
        utc=True
    )

    intraday["date"] = (
        timestamps.dt.tz_convert(TIMEZONE)
        .dt.tz_localize(None)
        .dt.normalize()
    )

    alpaca_daily = intraday.groupby("date")["close"].last()

    calendar = mcal.get_calendar("NASDAQ")

    schedule = calendar.schedule(
        start_date="2024-10-01",
        end_date="2026-11-25"
    )

    missing = schedule.index.difference(daily.index)

    print("\n========== CALENDAR ALIGNMENT ==========")

    print("Alpaca sessions:", len(alpaca_daily))
    print("Missing Yahoo sessions:", len(missing))

    assert len(missing) == 0, missing

    # Compare daily closing prices from both providers

    comparison = pd.DataFrame({
        "alpaca_close": alpaca_daily,
        "yahoo_close": daily["close"]
    }).loc[alpaca_daily.index]

    difference = (
        comparison["yahoo_close"]
        / comparison["alpaca_close"] - 1
    ).abs()

    print("\n========== PRICE ALIGNMENT ==========")

    print("Compared sessions:", len(comparison))

    print(
        "Median relative difference:",
        f"{difference.median():.4%}"
    )

    print(
        "Maximum relative difference:",
        f"{difference.max():.4%}"
    )

    print(
        "Differences above 1%:",
        (difference > 0.01).sum()
    )

    print("\nLargest differences:")

    print(
        comparison.loc[difference.nlargest(5).index]
    )


# 5. Main

if __name__ == "__main__":

    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} already exists")

    daily = download_data()

    verify_data(daily)

    verify_alignment(daily)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    daily.to_csv(OUTPUT, mode="x")

    print("\nLast five daily candles:")

    print(daily.tail())

    print(f"\nDataset saved to: {OUTPUT}")
