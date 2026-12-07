
# ============================================================
# INVEST AI - INTRADAY DATA DOWNLOAD
# ============================================================

# 1. IMPORT LIBRARIES

from datetime import datetime, timedelta, timezone
from pathlib import Path
import yfinance as yf


# 2. CONFIGURATION

TICKER = "INTC"
INTERVAL = "5m"
OUTPUT_PATH = Path("data/raw/intel_5m.csv")


# 3. DOWNLOAD FUNCTION

def download_intraday():

    now = datetime.now(timezone.utc)

    start = now - timedelta(days=58)
    end = now + timedelta(days=1)

    df = yf.Ticker(TICKER).history(
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        interval=INTERVAL,
        auto_adjust=True,
        prepost=False,
    )

    if df.empty:
        raise ValueError("No intraday data downloaded!")

    df = df[
        ["Open", "High", "Low", "Close", "Volume"]
    ].copy()

    df.index.name = "Datetime"
    df = df.reset_index()
    df = df.dropna().sort_values("Datetime")

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(OUTPUT_PATH, index=False)

    print("Dataset shape:", df.shape)
    print("First date:", df["Datetime"].min())
    print("Last date:", df["Datetime"].max())
    print("Saved to:", OUTPUT_PATH)


# 4. MAIN

if __name__ == "__main__":
    download_intraday()
