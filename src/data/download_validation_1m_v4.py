
# ============================================================
# INVEST AI V4 - DOWNLOAD FULL VALIDATION 1M DATA
# ============================================================

import os
from pathlib import Path

import numpy as np
import pandas as pd

from dotenv import load_dotenv

from alpaca.data.historical import (
    StockHistoricalDataClient
)
from alpaca.data.requests import (
    StockBarsRequest
)
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import (
    DataFeed,
    Adjustment
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_PATH = Path(
    "data/processed/intel_intraday_v4.npz"
)

CACHE_DIR = Path(
    "data/raw/validation_1m_sessions"
)

OUTPUT_PATH = Path(
    "data/raw/intel_1m_tcn_v4_validation_full.csv"
)

SYMBOL = "INTC"


# ============================================================
# 2. GET VALIDATION DATES
# ============================================================

def get_validation_dates():

    with np.load(
        DATASET_PATH,
        allow_pickle=False
    ) as data:

        dates = data["val_days"].astype(str).tolist()

    return dates


# ============================================================
# 3. NORMALIZE 1-MINUTE BARS
# ============================================================

def prepare_bars(df, session):

    required = [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]

    if any(col not in df.columns for col in required):
        raise ValueError(
            f"Missing Alpaca columns for {session}"
        )

    df = df[required].rename(columns={
        "timestamp": "Datetime",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume"
    })

    df["Datetime"] = pd.to_datetime(
        df["Datetime"],
        utc=True
    )

    local = df["Datetime"].dt.tz_convert(
        "America/New_York"
    )

    minutes = (
        local.dt.hour * 60
        + local.dt.minute
    )

    same_day = (
        local.dt.strftime("%Y-%m-%d")
        == session
    )

    # Regular US market session: 09:30 to 15:59
    df = df.loc[
        same_day
        & (minutes >= 570)
        & (minutes < 960)
    ].copy()

    return df.sort_values(
        "Datetime"
    ).reset_index(drop=True)


# ============================================================
# 4. DOWNLOAD ONE SESSION
# ============================================================

def download_session(client, session):

    start = pd.Timestamp(
        f"{session} 09:30",
        tz="America/New_York"
    )

    end = pd.Timestamp(
        f"{session} 16:01",
        tz="America/New_York"
    )

    request = StockBarsRequest(
        symbol_or_symbols=SYMBOL,
        timeframe=TimeFrame.Minute,
        start=start.to_pydatetime(),
        end=end.to_pydatetime(),
        feed=DataFeed.SIP,
        adjustment=Adjustment.ALL
    )

    response = client.get_stock_bars(request)

    raw = response.df.reset_index()

    if raw.empty:
        raise ValueError(
            f"No market data for {session}"
        )

    df = prepare_bars(raw, session)

    if df.empty:
        raise ValueError(
            f"No regular-session bars for {session}"
        )

    return df


# ============================================================
# 5. MAIN
# ============================================================

def main():

    load_dotenv()

    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")

    if not api_key or not secret_key:
        raise ValueError(
            "Alpaca credentials missing in .env"
        )

    dates = get_validation_dates()

    client = StockHistoricalDataClient(
        api_key,
        secret_key
    )

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_data = []

    print("\n===== DOWNLOAD FULL VALIDATION =====")
    print("Sessions to process:", len(dates))
    print("Start:", dates[0])
    print("End:", dates[-1])

    for index, session in enumerate(dates, 1):

        cache_file = (
            CACHE_DIR / f"INTC_1m_{session}.csv"
        )

        if cache_file.exists():

            df = pd.read_csv(cache_file)

            df["Datetime"] = pd.to_datetime(
                df["Datetime"],
                utc=True
            )

        else:

            df = download_session(
                client,
                session
            )

            df.to_csv(
                cache_file,
                index=False
            )

        all_data.append(df)

        print(
            f"[{index}/{len(dates)}] "
            f"{session} - {len(df)} bars"
        )

    # ========================================================
    # 6. MERGE ALL SESSIONS
    # ========================================================

    combined = pd.concat(
        all_data,
        ignore_index=True
    )

    combined = combined.sort_values(
        "Datetime"
    ).reset_index(drop=True)

    if combined["Datetime"].duplicated().any():
        raise ValueError(
            "Duplicate 1-minute timestamps"
        )

    actual_dates = set(
        combined["Datetime"]
        .dt.tz_convert("America/New_York")
        .dt.strftime("%Y-%m-%d")
    )

    missing_dates = (
        set(dates) - actual_dates
    )

    if missing_dates:
        raise ValueError(
            f"Missing sessions: {sorted(missing_dates)}"
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    combined.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n===== DATASET READY =====")
    print("Shape:", combined.shape)
    print("Trading sessions:", len(actual_dates))
    print("First date:", combined["Datetime"].min())
    print("Last date:", combined["Datetime"].max())
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
