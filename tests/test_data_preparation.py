import numpy as np
import pandas as pd
import pytest

from src.data.data_preparation import (
    validate_data, calculate_returns, create_sequences, split_data, normalize_data
)


def synthetic_data(n=120):
    dates = pd.bdate_range('2024-01-01', periods=n)
    close = 100 + np.arange(n) * 0.25
    return pd.DataFrame({
        'Date': dates,
        'Open': close - 0.2,
        'High': close + 0.5,
        'Low': close - 0.5,
        'Close': close,
        'Volume': 1000,
    })


def test_pipeline_and_no_future_normalization():
    df = synthetic_data()
    validate_data(df)
    seqs = create_sequences(calculate_returns(df), window_size=10)
    assert seqs.X.shape == (109, 10, 1)
    assert seqs.y.shape == (109,)
    tr, va, te = split_data(seqs)
    normalized = normalize_data(tr[0], va[0], te[0])
    assert abs(float(normalized[0].mean())) < 1e-5
    assert abs(float(normalized[0].std()) - 1) < 1e-5


def test_duplicate_dates_rejected():
    df = synthetic_data(15)
    df.loc[1, 'Date'] = df.loc[0, 'Date']
    with pytest.raises(ValueError, match='Duplicate'):
        validate_data(df)
