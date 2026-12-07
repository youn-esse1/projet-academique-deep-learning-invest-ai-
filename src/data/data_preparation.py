"""Chronological market-data preparation for a next-session close/close return GRU."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import DATA_PATH, WINDOW_SIZE, TRAIN_RATIO, VAL_RATIO

REQUIRED = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
PRICE_COLS = ['Open', 'High', 'Low', 'Close']


@dataclass
class Sequences:
    X: np.ndarray
    y: np.ndarray
    dates: pd.DatetimeIndex  # date of the target session


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    df['Date'] = pd.to_datetime(df['Date'], errors='raise')
    for col in PRICE_COLS + ['Volume']:
        df[col] = pd.to_numeric(df[col], errors='raise')
    return df.sort_values('Date').reset_index(drop=True)


def validate_data(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError('Dataset is empty.')
    if df[REQUIRED].isna().any().any():
        raise ValueError('Missing values in required columns.')
    if df['Date'].duplicated().any():
        raise ValueError('Duplicate trading dates.')
    if not df['Date'].is_monotonic_increasing:
        raise ValueError('Dates are out of order.')
    if (df['Date'].dt.day_of_week >= 5).any():
        raise ValueError('Weekend rows found. Check the data provider.')
    if not np.isfinite(df[PRICE_COLS + ['Volume']].to_numpy(dtype=np.float64)).all():
        raise ValueError('NaN or infinite price/volume.')
    if (df[PRICE_COLS] <= 0).any().any() or (df['Volume'] < 0).any():
        raise ValueError('Non-positive price or negative volume.')
    # Yahoo adjusted OHLC should obey these intra-day relationships; small tolerance for rounding.
    if (df['High'] + 1e-6 < df[['Open', 'Close', 'Low']].max(axis=1)).any():
        raise ValueError('High is below an OHLC component.')
    if (df['Low'] - 1e-6 > df[['Open', 'Close', 'High']].min(axis=1)).any():
        raise ValueError('Low exceeds an OHLC component.')


def calculate_returns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['Return'] = df['Close'].pct_change(fill_method=None)
    return df.dropna(subset=['Return']).reset_index(drop=True)


def create_sequences(df: pd.DataFrame, window_size: int = WINDOW_SIZE) -> Sequences:
    if len(df) <= window_size:
        raise ValueError('Not enough rows to create one labelled sequence.')
    returns = df['Return'].to_numpy(dtype=np.float32)
    count = len(returns) - window_size
    X = np.stack([returns[i:i + window_size] for i in range(count)])[:, :, None]
    y = returns[window_size:].copy()
    dates = pd.DatetimeIndex(df['Date'].iloc[window_size:])
    return Sequences(X=X, y=y, dates=dates)


def split_data(seqs: Sequences):
    """Split by label date; validation/test windows may use already-known earlier history."""
    n = len(seqs.y)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))
    if train_end < 1 or val_end <= train_end or val_end >= n:
        raise ValueError('Dataset too small for chronological 70/15/15 split.')
    return (
        (seqs.X[:train_end], seqs.y[:train_end]),
        (seqs.X[train_end:val_end], seqs.y[train_end:val_end]),
        (seqs.X[val_end:], seqs.y[val_end:]),
    )


def normalize_data(X_train, X_val, X_test):
    # Fit only on historical training inputs, never on validation/test labels.
    mean = float(X_train.mean(dtype=np.float64))
    std = float(X_train.std(dtype=np.float64))
    if not np.isfinite(std) or std <= 0:
        raise ValueError('Cannot normalize: standard deviation is zero or invalid.')
    return (
        ((X_train - mean) / std).astype(np.float32),
        ((X_val - mean) / std).astype(np.float32),
        ((X_test - mean) / std).astype(np.float32),
        mean,
        std,
    )


def main():
    df = load_data()
    validate_data(df)
    df = calculate_returns(df)
    seqs = create_sequences(df)
    train, val, test = split_data(seqs)
    X_train, X_val, X_test, mean, std = normalize_data(train[0], val[0], test[0])
    print('Data quality checks passed')
    print(f'Rows after return calculation: {len(df)}')
    print(f'Train: {X_train.shape}, {train[1].shape}')
    print(f'Validation: {X_val.shape}, {val[1].shape}')
    print(f'Test: {X_test.shape}, {test[1].shape}')
    print(f'Normalized train mean={X_train.mean():.6f}, std={X_train.std():.6f}')


if __name__ == '__main__':
    main()
