"""Download completed Intel daily candles and keep a dated data snapshot."""
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from config.settings import DATA_PATH, SNAPSHOT_DIR, TICKER, START_DATE


def download_data():
    # yfinance's 'end' is EXCLUSIVE. Exclude today's NY session even if it is in progress.
    today_new_york = datetime.now(ZoneInfo('America/New_York')).date()
    df = yf.download(
        TICKER,
        start=START_DATE,
        end=today_new_york.isoformat(),
        interval='1d',
        auto_adjust=True,
        multi_level_index=False,
        progress=False,
    )
    if df is None or df.empty:
        raise RuntimeError('No data returned by Yahoo Finance. Check your connection.')
    required = {'Open', 'High', 'Low', 'Close', 'Volume'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing downloaded columns: {required - set(df.columns)}')

    df.index.name = 'Date'
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    # A snapshot helps identify later changes to provider-adjusted historical prices.
    stamp = datetime.now(ZoneInfo('UTC')).strftime('%Y%m%dT%H%M%SZ')
    snapshot = SNAPSHOT_DIR / f'intel_{stamp}.csv'
    df.to_csv(snapshot)
    df.to_csv(DATA_PATH)
    print(f'Saved {len(df)} rows: {df.index.min().date()} to {df.index.max().date()}')
    print(f'Dataset: {DATA_PATH}')
    print(f'Snapshot: {snapshot}')
    return df


def main():
    download_data()


if __name__ == '__main__':
    main()
