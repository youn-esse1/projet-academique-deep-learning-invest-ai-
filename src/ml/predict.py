"""Load a frozen checkpoint and predict next-session returns without retraining."""
import numpy as np
import pandas as pd
import torch

from src.data.data_preparation import calculate_returns, create_sequences, validate_data
from src.ml.gru_model import GRUModel


def load_checkpoint(path):
    # Only load a checkpoint you created or otherwise trust.
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = GRUModel(
        input_size=int(checkpoint['input_size']),
        hidden_size=int(checkpoint['hidden_size']),
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint


def predict_period(raw_df, model, checkpoint, start, end):
    """Signal after session t close, predicted t+1 close/close return, filled at t+1 open."""
    validate_data(raw_df)
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    as_of = pd.Timestamp(checkpoint['as_of'])
    if start_ts <= as_of:
        raise ValueError('Simulation start must be AFTER the model training cutoff.')
    if end_ts < start_ts:
        raise ValueError('End date precedes start date.')

    returns_df = calculate_returns(raw_df)
    seqs = create_sequences(returns_df, window_size=int(checkpoint['window_size']))
    indices = np.where((seqs.dates >= start_ts) & (seqs.dates <= end_ts))[0]
    if len(indices) == 0:
        raise ValueError('No completed trading sessions in the specified range.')

    normalized = ((seqs.X[indices] - float(checkpoint['mean'])) / float(checkpoint['std']))
    with torch.no_grad():
        forecasts = model(torch.as_tensor(normalized, dtype=torch.float32)).numpy().ravel()

    offset = int(checkpoint['window_size'])
    rows = []
    for i, predicted_return in zip(indices, forecasts):
        target_row = i + offset
        signal_row = target_row - 1
        rows.append({
            'signal_date': returns_df.loc[signal_row, 'Date'].strftime('%Y-%m-%d'),
            'execution_date': returns_df.loc[target_row, 'Date'].strftime('%Y-%m-%d'),
            'predicted_return': float(predicted_return),
            'actual_close_to_close_return': float(returns_df.loc[target_row, 'Return']),
            'signal_close': float(returns_df.loc[signal_row, 'Close']),
            'open_price': float(returns_df.loc[target_row, 'Open']),
            'low_price': float(returns_df.loc[target_row, 'Low']),
            'close_price': float(returns_df.loc[target_row, 'Close']),
        })
    return pd.DataFrame(rows)
