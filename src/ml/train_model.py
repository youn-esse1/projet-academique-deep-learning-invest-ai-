"""Train/validate GRU, select best epoch, evaluate once on historical holdout."""
import argparse
import copy
import hashlib
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import settings as cfg
from src.data.data_preparation import (
    load_data, validate_data, calculate_returns, create_sequences, split_data, normalize_data
)
from src.ml.gru_model import GRUModel


def mse(actual, predicted):
    return float(np.mean(np.square(np.asarray(actual) - np.asarray(predicted))))


def predict_tensor(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(X, dtype=torch.float32)).cpu().numpy().ravel()


def train_model(model, X_train, y_train, X_val, y_val):
    dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train[:, None]))
    loader = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
    loss_fn = nn.MSELoss()
    best_val = float('inf')
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    history = []

    for epoch in range(1, cfg.EPOCHS + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        train_loss = total / len(dataset)
        val_loss = mse(y_val, predict_tensor(model, X_val))
        history.append({'epoch': epoch, 'train_mse': train_loss, 'val_mse': val_loss})
        print(f'Epoch {epoch:02d}/{cfg.EPOCHS} | Train MSE x1e4: {train_loss*1e4:.4f}'
              f' | Val MSE x1e4: {val_loss*1e4:.4f}')

        if val_loss < best_val - 1e-10:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= cfg.PATIENCE:
            print(f'Early stopping at epoch {epoch}')
            break

    if best_state is None:
        raise RuntimeError('No valid model state was learned.')
    model.load_state_dict(best_state)
    print(f'Best epoch: {best_epoch} | Best validation MSE x1e4: {best_val*1e4:.4f}')
    return pd.DataFrame(history), best_epoch, best_val


def main(argv=None):
    parser = argparse.ArgumentParser(description='Train the GRU on historical Intel data.')
    parser.add_argument('--as-of', default=cfg.DEFAULT_TRAIN_AS_OF,
                        help='Last allowable trading date for training AND historical test (YYYY-MM-DD).')
    args = parser.parse_args(argv)
    as_of = pd.Timestamp(args.as_of).normalize()

    torch.manual_seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    random.seed(cfg.SEED)

    full_df = load_data(cfg.DATA_PATH)
    validate_data(full_df)
    # Enforce the historical information boundary for any future replay.
    df = full_df[full_df['Date'] <= as_of].copy().reset_index(drop=True)
    if len(df) < 100:
        raise ValueError('Too few historical rows before --as-of.')
    source_digest = hashlib.sha256(df.to_csv(index=False).encode('utf-8')).hexdigest()
    actual_last_date = df['Date'].iloc[-1].strftime('%Y-%m-%d')
    df = calculate_returns(df)
    seqs = create_sequences(df, cfg.WINDOW_SIZE)
    train, val, test = split_data(seqs)
    X_train, X_val, X_test, mean, std = normalize_data(train[0], val[0], test[0])

    model = GRUModel(input_size=1, hidden_size=cfg.HIDDEN_SIZE)
    history, best_epoch, best_val = train_model(
        model, X_train, train[1], X_val, val[1]
    )
    val_pred = predict_tensor(model, X_val)
    test_pred = predict_tensor(model, X_test)
    val_base = mse(val[1], np.zeros_like(val[1]))
    test_mse = mse(test[1], test_pred)
    test_base = mse(test[1], np.zeros_like(test[1]))
    print(f'Validation: GRU MSE={mse(val[1], val_pred):.8f}; zero baseline={val_base:.8f}')
    print(f'Holdout test: GRU MSE={test_mse:.8f}; zero baseline={test_base:.8f}')

    cfg.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'mean': mean,
        'std': std,
        'window_size': cfg.WINDOW_SIZE,
        'hidden_size': cfg.HIDDEN_SIZE,
        'input_size': 1,
        'ticker': cfg.TICKER,
        'as_of': args.as_of,
        'training_data_last_date': actual_last_date,
        'historical_subset_sha256': source_digest,
        'best_epoch': best_epoch,
        'best_val_mse': best_val,
    }, cfg.MODEL_PATH)
    history.to_csv(cfg.RESULTS_DIR / 'training_history.csv', index=False)
    test_dates = seqs.dates[-len(test[1]):]
    pd.DataFrame({
        'Date': test_dates,
        'actual_return': test[1],
        'predicted_return': test_pred,
    }).to_csv(cfg.RESULTS_DIR / 'historical_test_predictions.csv', index=False)
    metrics = {
        'as_of': args.as_of,
        'training_data_last_date': actual_last_date,
        'train_count': len(train[1]),
        'val_count': len(val[1]),
        'test_count': len(test[1]),
        'best_epoch': best_epoch,
        'validation_mse': mse(val[1], val_pred),
        'validation_baseline_mse': val_base,
        'test_mse': test_mse,
        'test_baseline_mse': test_base,
    }
    (cfg.RESULTS_DIR / 'model_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(f'Checkpoint saved to {cfg.MODEL_PATH}')
    print('Historical test results saved. Do not tune hyperparameters using the test result.')
    return metrics


if __name__ == '__main__':
    main()
