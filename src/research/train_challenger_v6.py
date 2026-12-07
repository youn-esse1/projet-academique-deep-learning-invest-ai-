#!/usr/bin/env python3
"""Experimental V6: causal 60-minute profit prediction. Never modifies V5."""
import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

WINDOW = 16
HORIZON = 60
BASE = [
    'return_1', 'candle_body', 'range_pct', 'close_location', 'log_volume',
    'relative_volume_12', 'momentum_6', 'volatility_12', 'rsi_14',
    'atr_14_pct', 'ema_gap_12', 'session_progress', 'daily_return',
    'daily_momentum_5', 'daily_momentum_20', 'daily_volatility_20',
    'daily_rsi_14', 'daily_ema_gap_50', 'daily_relative_volume',
]
EXTRA = [
    'momentum_3', 'momentum_12', 'volatility_6', 'ema_spread_6_24',
    'range_position_12', 'session_return', 'vwap_gap', 'volume_surge',
]
FEATURES = BASE + EXTRA
SPLITS = {
    'TRAIN': ('2024-11-01', '2026-05-11'),
    'VAL': ('2026-05-12', '2026-06-09'),
    'CALIBRATION': ('2026-06-10', '2026-07-09'),
    'DEVELOPMENT': ('2026-07-10', '2026-08-06'),
    'HOLDOUT': ('2026-08-07', '2026-11-25'),
}
V5_RUNS = [
    ('results/experiments/v5/hybrid_strategy/20261202T122537378729Z/signals.csv', 'r', 'p'),
    ('results/experiments/v5/ranking_holdout/20261202T123308474338Z/signals.csv', 'predicted_return', 'probability'),
]


def add_features(g):
    """One session, sorted by completed bar timestamp; no future data."""
    g = g.copy()
    c, v = g['close'].astype(float), g['volume'].astype(float)
    if (c <= 0).any() or (v < 0).any():
        raise ValueError('Invalid OHLCV')
    g['momentum_3'] = c / c.shift(3) - 1
    g['momentum_12'] = c / c.shift(12) - 1
    g['volatility_6'] = c.pct_change(fill_method=None).rolling(6).std()
    g['ema_spread_6_24'] = c.ewm(span=6, adjust=False).mean() / c.ewm(span=24, adjust=False).mean() - 1
    lo = g['low'].rolling(12).min()
    hi = g['high'].rolling(12).max()
    width = hi - lo
    g['range_position_12'] = ((c - lo) / width).where(width.ne(0), 0.5)
    g['session_return'] = c / float(g['open'].iloc[0]) - 1
    typical = (g['high'] + g['low'] + c) / 3
    vwap = (typical * v).cumsum() / v.cumsum().replace(0, np.nan)
    g['vwap_gap'] = c / vwap - 1
    g['volume_surge'] = v.rolling(3).mean() / v.rolling(12).mean().replace(0, np.nan) - 1
    return g


def build_dataset(root):
    f = pd.read_csv(root / 'data/processed/intel_features_v5.csv')
    l = pd.read_csv(root / 'data/processed/intel_profit_labels_v5.csv')
    f['session'] = f['session'].astype(str)
    l['session'] = l['session'].astype(str)
    f['bar_end'] = pd.to_datetime(f['bar_end'], utc=True)
    l['signal_time'] = pd.to_datetime(l['signal_time'], utc=True)
    l = l.loc[(l['horizon_min'] == HORIZON) & (l['available_history'] >= WINDOW)].copy()
    l = l.loc[l['session'].between(SPLITS['TRAIN'][0], SPLITS['HOLDOUT'][1])]
    if l.duplicated(['session', 'signal_time']).any() or f.duplicated(['session', 'bar_end']).any():
        raise ValueError('Duplicate timestamps')
    if not np.isfinite(l['net_return']).all():
        raise ValueError('Nonfinite labels')
    if not np.array_equal(l['profitable'].to_numpy(), (l['net_return'] > 0).astype(int).to_numpy()):
        raise ValueError('Profit labels inconsistent with net returns')
    # The signal precedes the simulated entry and the target is resolved before close.
    entry = pd.to_datetime(l['entry_time'], utc=True)
    exit_at = pd.to_datetime(l['exit_observed_at'], utc=True)
    market_close = pd.to_datetime(l['market_close'], utc=True)
    if not ((entry > l['signal_time']) & (exit_at >= entry) & (exit_at <= market_close)).all():
        raise ValueError('Label timestamp inconsistency')
    windows, rows = [], []
    label_groups = {d: x for d, x in l.groupby('session', sort=False)}
    for day, g in f.groupby('session', sort=True):
        if day not in label_groups:
            continue
        g = add_features(g.sort_values('bar_end').reset_index(drop=True))
        index = pd.DatetimeIndex(g['bar_end'])
        if len(index) > 1 and not (np.diff(index.asi8) == pd.Timedelta(minutes=5).value).all():
            # datetime resolution may differ across pandas versions; use timestamps directly.
            if not (index[1:] - index[:-1] == pd.Timedelta(minutes=5)).all():
                raise ValueError(f'Non-contiguous 5m session: {day}')
        if not (g['daily_source_date'].astype(str).str[:10] < day).all():
            raise ValueError(f'Future daily context: {day}')
        ready = g['features_ready'].astype(str).str.lower().isin(['true', '1', '1.0']).to_numpy()
        values = g[FEATURES].to_numpy(dtype=np.float32)
        for row in label_groups[day].sort_values('signal_time').itertuples(index=False):
            i = index.get_indexer([row.signal_time])[0]
            if i < WINDOW - 1:
                raise ValueError(f'Label/window mismatch: {day} {row.signal_time}')
            window = values[i-WINDOW+1:i+1]
            if not ready[i-WINDOW+1:i+1].all() or not np.isfinite(window).all():
                raise ValueError(f'Incomplete feature window: {day} {row.signal_time}')
            windows.append(window.copy())
            rows.append({'session': day, 'signal_time': row.signal_time,
                         'actual_return': float(row.net_return), 'profitable': int(row.profitable)})
    if len(rows) != len(l) or not rows:
        raise ValueError(f'Label coverage mismatch: {len(rows)}/{len(l)}')
    meta = pd.DataFrame(rows)
    meta['split'] = ''
    for name, (start, end) in SPLITS.items():
        meta.loc[meta['session'].between(start, end), 'split'] = name
    if (meta['split'] == '').any():
        raise ValueError('Unassigned split')
    X = np.stack(windows)
    for name in SPLITS:
        g = meta.loc[meta['split'] == name]
        if len(g) == 0 or g['profitable'].nunique() != 2:
            raise ValueError(f'Empty or single-class split: {name}')
        print(f'{name:12s} sessions={g.session.nunique():3d} samples={len(g):5d} profitable={g.profitable.mean():.4f}', flush=True)
    # Scaler fitted strictly on train windows; not on validation or holdout.
    train = X[meta['split'].eq('TRAIN').to_numpy()]
    mean = train.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = train.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std[std < 1e-8] = 1.0
    X = ((X - mean) / std).clip(-10.0, 10.0).astype(np.float32)
    if not np.isfinite(X).all():
        raise ValueError('Nonfinite standardized features')
    return X, meta, mean, std


class CausalBlock(nn.Module):
    def __init__(self, n_in, n_out, dilation):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(n_in, n_out, kernel_size=3, dilation=dilation)
        self.skip = nn.Identity() if n_in == n_out else nn.Conv1d(n_in, n_out, 1)
        self.norm = nn.LayerNorm(n_out)
        self.dropout = nn.Dropout(0.15)

    def forward(self, x):
        h = self.conv(F.pad(x, (self.pad, 0)))
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        return self.skip(x) + self.dropout(F.gelu(h))


class Challenger(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == 'TCN':
            self.encoder = nn.Sequential(CausalBlock(len(FEATURES), 48, 1), CausalBlock(48, 48, 2), CausalBlock(48, 48, 4))
        elif kind == 'GRU':
            self.encoder = nn.GRU(len(FEATURES), 48, num_layers=2, dropout=0.15, batch_first=True)
        else:
            raise ValueError(kind)
        self.head = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 32), nn.GELU(), nn.Dropout(0.15), nn.Linear(32, 2))

    def forward(self, x):
        if self.kind == 'TCN':
            h = self.encoder(x.transpose(1, 2))[:, :, -1]
        else:
            h = self.encoder(x)[0][:, -1, :]
        out = self.head(h)
        return out[:, 0], out[:, 1]


def objective(logits, returns_pp, y, target_pp):
    classification = F.binary_cross_entropy_with_logits(logits, y)
    regression = F.smooth_l1_loss(returns_pp, target_pp, beta=0.5)
    pos, neg = logits[y > 0.5], logits[y <= 0.5]
    n = min(pos.numel(), neg.numel())
    ranking = F.softplus(neg[:n] - pos[:n]).mean() if n else logits.new_zeros(())
    return classification + 0.25 * regression + 0.20 * ranking


def infer(model, X, device, batch=512):
    model.eval()
    scores, returns = [], []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            a, b = model(torch.from_numpy(X[i:i+batch]).to(device))
            scores.append(a.sigmoid().cpu().numpy())
            returns.append(b.cpu().numpy() / 100)
    return np.concatenate(scores), np.concatenate(returns)


def train_one(kind, X, meta, args, device, out, mean, std):
    seed = args.seed + (0 if kind == 'TCN' else 1)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    tr = meta['split'].eq('TRAIN').to_numpy()
    va = meta['split'].eq('VAL').to_numpy()
    y = meta['profitable'].to_numpy(dtype=np.float32)
    r = meta['actual_return'].to_numpy(dtype=np.float32) * 100
    dataset = TensorDataset(torch.from_numpy(X[tr]), torch.from_numpy(y[tr]), torch.from_numpy(r[tr]))
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0)
    model = Challenger(kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    best_ap, best_state, best_epoch, stale = -1.0, None, None, 0
    curves = []
    print(f'\n========== {kind} | parameters={sum(p.numel() for p in model.parameters())} ==========', flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for xb, yb, rb in loader:
            xb, yb, rb = xb.to(device), yb.to(device), rb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, returns_pp = model(xb)
            loss = objective(logits, returns_pp, yb, rb)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach().cpu()) * len(xb)
            count += len(xb)
        p, pred_r = infer(model, X[va], device)
        ap = float(average_precision_score(y[va], p))
        auc = float(roc_auc_score(y[va], p))
        curves.append({'model': kind, 'epoch': epoch, 'train_loss': total/count, 'val_ap': ap, 'val_auc': auc})
        print(f'{kind} epoch={epoch:02d} loss={total/count:.5f} val_AP={ap:.5f} val_AUC={auc:.5f}', flush=True)
        if ap > best_ap + 1e-5:
            best_ap, best_epoch, stale = ap, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    torch.save({'version': 'V6-experimental', 'architecture': kind, 'window': WINDOW,
                'horizon': HORIZON, 'features': FEATURES, 'mean': mean.tolist(), 'std': std.tolist(),
                'state_dict': best_state, 'best_epoch': best_epoch, 'val_ap': best_ap,
                'return_unit': 'percentage_points', 'score_type': 'uncalibrated_sigmoid'}, out / f'{kind.lower()}.pt')
    print(f'{kind} BEST epoch={best_epoch} val_AP={best_ap:.5f}', flush=True)
    p, r = infer(model, X, device)
    return p, r, curves


def metrics(frame, model, split):
    y, p, r, actual = [frame[k].to_numpy() for k in ['profitable', 'p', 'r', 'actual_return']]
    n = max(1, int(len(frame) * 0.05))
    top = frame.sort_values('p', ascending=False, kind='stable').head(n)
    spearman = pd.Series(r).rank().corr(pd.Series(actual).rank())
    return {'split': split, 'model': model, 'n': len(frame),
            'base_rate': float(y.mean()), 'roc_auc': float(roc_auc_score(y, p)),
            'ap': float(average_precision_score(y, p)), 'brier': float(brier_score_loss(y, p)),
            'mae_pp': float(np.abs(r - actual).mean()*100),
            'spearman': float(spearman), 'top5_n': n,
            'top5_win_pct': float(top['profitable'].mean()*100),
            'top5_net_mean_pct': float(top['actual_return'].mean()*100),
            'max_score': float(p.max())}


def run(root, args, device):
    X, meta, mean, std = build_dataset(root)
    print('Dataset:', X.shape, '| device:', device, flush=True)
    out = root / 'results/experiments/v6/challenger' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True, exist_ok=False)
    config = {'version': 'V6-experimental', 'scope': 'RESEARCH_ONLY', 'window': WINDOW, 'horizon_min': HORIZON,
              'features': FEATURES, 'splits': SPLITS, 'epochs_max': args.epochs, 'patience': args.patience,
              'batch': args.batch, 'seed': args.seed, 'selection_metric': 'VAL average precision',
              'loss': 'BCE + 0.25 SmoothL1(return percentage points) + 0.20 pairwise ranking',
              'holdout_previously_examined_for_v5': True, 'v5_unchanged': True}
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    p1, r1, c1 = train_one('TCN', X, meta, args, device, out, mean, std)
    p2, r2, c2 = train_one('GRU', X, meta, args, device, out, mean, std)
    pd.DataFrame(c1 + c2).to_csv(out / 'training_curves.csv', index=False)
    evaluation = meta.loc[meta['split'] != 'TRAIN'].copy()
    mask = meta['split'].ne('TRAIN').to_numpy()
    forecasts, reports = [], []
    for kind, p, r in [('V6_TCN', p1, r1), ('V6_GRU', p2, r2), ('V6_ENSEMBLE', (p1+p2)/2, (r1+r2)/2)]:
        df = evaluation.assign(model=kind, p=p[mask], r=r[mask])
        forecasts.append(df)
        for name, g in df.groupby('split', sort=False):
            reports.append(metrics(g, kind, name))
    for rel, rcol, pcol in V5_RUNS:
        path = root / rel
        if not path.exists():
            print('V5 comparison file unavailable:', path)
            continue
        old = pd.read_csv(path, usecols=['session', 'signal_time', rcol, pcol])
        old['session'] = old['session'].astype(str)
        old['signal_time'] = pd.to_datetime(old['signal_time'], utc=True)
        old = old.rename(columns={rcol: 'r', pcol: 'p'})
        merged = evaluation.merge(old, on=['session', 'signal_time'], how='inner', validate='one_to_one')
        for name, g in merged.groupby('split', sort=False):
            n_expected = int(evaluation['split'].eq(name).sum())
            if len(g) != n_expected:
                print(f'WARNING: V5 alignment incomplete for {name}: {len(g)}/{n_expected}; comparison skipped')
                continue
            if not np.isfinite(g[['p', 'r']].to_numpy()).all() or not g['p'].between(0, 1).all():
                raise ValueError('Invalid V5 scores')
            reports.append(metrics(g, 'V5_ENSEMBLE', name))
            forecasts.append(g.assign(model='V5_ENSEMBLE'))
    pd.concat(forecasts, ignore_index=True).to_csv(out / 'predictions.csv', index=False)
    results = pd.DataFrame(reports)
    results.to_csv(out / 'metrics.csv', index=False)
    cols = ['split', 'model', 'n', 'base_rate', 'roc_auc', 'ap', 'brier', 'mae_pp', 'top5_win_pct', 'top5_net_mean_pct', 'max_score']
    print('\n========== CHALLENGER COMPARISON ==========', flush=True)
    print(results[cols].sort_values(['split', 'model']).round(5).to_string(index=False), flush=True)
    print('\nSaved:', out, flush=True)
    print('V6 TRAINING COMPLETED - RESEARCH ONLY', flush=True)
    print('V5 and official portfolio: NOT MODIFIED', flush=True)
    return out


def self_test():
    rng = np.random.default_rng(42)
    dates = ['2025-02-03', '2025-02-04', '2026-05-12', '2026-06-10', '2026-07-10', '2026-08-07']
    fs, ls = [], []
    for day in dates:
        t = pd.date_range(day + 'T13:35:00Z', periods=78, freq='5min')
        c = 50 + np.cumsum(rng.normal(0, 0.05, len(t)))
        g = pd.DataFrame({k: rng.normal(size=78) for k in BASE})
        g = g.assign(session=day, bar_end=t, daily_source_date=(pd.Timestamp(day)-pd.Timedelta(days=1)).strftime('%Y-%m-%d'), features_ready=np.arange(78)>=14, open=c, high=c+0.1, low=c-0.1, close=c, volume=rng.integers(10000, 30000, 78))
        fs.append(g)
        # Verify that extending a prefix does not change any feature in that prefix.
        a = add_features(g.iloc[:40])[EXTRA].to_numpy()
        b = add_features(g)[EXTRA].iloc[:40].to_numpy()
        np.testing.assert_allclose(a, b, equal_nan=True)
        for i in range(29, 66):
            r = 0.004 if i % 3 == 0 else -0.003
            ls.append({'session': day, 'signal_time': t[i], 'horizon_min': 60, 'available_history': i-13,
                       'net_return': r, 'profitable': int(r>0), 'entry_time': t[i]+pd.Timedelta(minutes=1),
                       'exit_observed_at': t[i]+pd.Timedelta(minutes=60), 'market_close': t[-1]})
    with TemporaryDirectory(prefix='v6_self_test_') as tmp:
        root = Path(tmp)
        data = root / 'data/processed'
        data.mkdir(parents=True)
        pd.concat(fs).to_csv(data/'intel_features_v5.csv', index=False)
        pd.DataFrame(ls).to_csv(data/'intel_profit_labels_v5.csv', index=False)
        args = argparse.Namespace(epochs=2, patience=1, batch=32, seed=42)
        out = run(root, args, torch.device('cpu'))
        assert all((out / p).exists() for p in ['tcn.pt', 'gru.pt', 'metrics.csv', 'predictions.csv', 'config.json', 'training_curves.csv'])
        for kind in ('tcn', 'gru'):
            ckpt = torch.load(out / f'{kind}.pt', map_location='cpu', weights_only=True)
            m = Challenger(ckpt['architecture'])
            m.load_state_dict(ckpt['state_dict'])
    print('V6 SELF TEST: PASSED (synthetic only)')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.self_test:
        self_test()
        return
    if min(args.epochs, args.patience, args.batch) < 1:
        p.error('epochs, patience, batch must be positive')
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else 'cpu' if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use --device cpu')
    run(args.root.resolve(), args, device)


if __name__ == '__main__':
    main()
