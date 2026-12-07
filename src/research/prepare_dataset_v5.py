
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.ingestion.intraday_features_v5 import FEATURES


# 1. Configuration

DATA_FEATURES = Path(
    "data/processed/intel_features_v5.csv"
)

DATA_LABELS = Path(
    "data/processed/intel_profit_labels_v5.csv"
)

OUTPUT_DEV = Path(
    "data/processed/intel_development_v5.npz"
)

OUTPUT_HOLDOUT = Path(
    "data/processed/intel_holdout_v5.npz"
)

HOLDOUT_START = pd.Timestamp("2026-08-07")

WINDOW_SIZES = [12, 16, 24, 32]

HORIZONS = [15, 30, 60]


# 2. Load features and labels

def load_data():

    features = pd.read_csv(
        DATA_FEATURES,
        dtype={"features_ready": bool}
    )

    labels = pd.read_csv(DATA_LABELS)

    features["session"] = pd.to_datetime(
        features["session"]
    )

    labels["session"] = pd.to_datetime(
        labels["session"]
    )

    features["bar_end"] = pd.to_datetime(
        features["bar_end"],
        utc=True
    )

    for column in [
        "signal_time",
        "planned_exit_time"
    ]:

        labels[column] = pd.to_datetime(
            labels[column],
            utc=True
        )

    features = features.sort_values(
        "bar_end"
    ).reset_index(drop=True)

    labels = labels.sort_values(
        ["signal_time", "horizon_min"]
    ).reset_index(drop=True)

    assert not features["bar_end"].duplicated().any()

    assert not labels.duplicated(
        ["signal_time", "horizon_min"]
    ).any()

    # Verify feature readiness

    finite = np.isfinite(
        features[FEATURES].to_numpy(dtype=float)
    ).all(axis=1)

    assert np.array_equal(
        finite,
        features["features_ready"].to_numpy()
    )

    # Verify continuity within trading sessions

    gaps = features.groupby("session")["bar_end"].diff()

    assert gaps.dropna().eq(
        pd.Timedelta(minutes=5)
    ).all()

    # Count consecutive available feature rows

    ready = features["features_ready"]

    features["history_count"] = ready.groupby([
        features["session"],
        (~ready).cumsum()
    ]).cumsum().astype(int)

    assert np.isfinite(labels["net_return"]).all()

    assert (
        labels["profitable"]
        == (labels["net_return"] > 0).astype(int)
    ).all()

    return features, labels


# 3. Build one dataset partition

def build_partition(features, labels):

    features = features.loc[
        features["features_ready"]
    ].reset_index(drop=True)

    labels = labels.loc[
        labels["available_history"] >= min(WINDOW_SIZES)
    ].copy()

    assert not labels.empty

    # Verify metadata consistency across horizons

    grouped = labels.groupby("signal_time")

    assert grouped.size().eq(len(HORIZONS)).all()

    assert grouped["session"].nunique().eq(1).all()

    assert grouped["available_history"].nunique().eq(1).all()

    # One row per decision time

    metadata = (
        labels.drop_duplicates("signal_time")
        .set_index("signal_time")
        .sort_index()
    )

    signals = metadata.index

    # Multi-horizon regression targets

    y_return = labels.pivot(
        index="signal_time",
        columns="horizon_min",
        values="net_return"
    ).reindex(
        index=signals,
        columns=HORIZONS
    )

    # Multi-horizon classification targets

    y_class = labels.pivot(
        index="signal_time",
        columns="horizon_min",
        values="profitable"
    ).reindex(
        index=signals,
        columns=HORIZONS
    )

    assert not y_return.isna().any().any()
    assert not y_class.isna().any().any()

    # Find the final historical candle for each decision

    feature_index = pd.DatetimeIndex(
        features["bar_end"]
    )

    end_idx = feature_index.get_indexer(signals)

    assert (end_idx >= 0).all()

    # Verify history length

    history = metadata[
        "available_history"
    ].to_numpy(dtype=np.int64)

    expected_history = features.iloc[end_idx][
        "history_count"
    ].to_numpy()

    assert np.array_equal(
        history,
        expected_history
    )

    # Verify matching trading sessions

    feature_sessions = features["session"].to_numpy(
        dtype="datetime64[ns]"
    )

    sample_sessions = metadata["session"].to_numpy(
        dtype="datetime64[ns]"
    )

    assert np.array_equal(
        feature_sessions[end_idx],
        sample_sessions
    )

    # Conservative label end for future walk-forward splits

    label_end = grouped["planned_exit_time"].max()

    label_end = label_end.reindex(signals)

    dataset = {

        "feature_values": features[FEATURES].to_numpy(
            dtype=np.float32
        ),

        "feature_names": np.array(FEATURES),

        "feature_bar_end": features["bar_end"].to_numpy(
            dtype="datetime64[ns]"
        ),

        "feature_session": feature_sessions,

        "end_idx": end_idx,

        "available_history": history,

        "signal_time": signals.to_numpy(
            dtype="datetime64[ns]"
        ),

        "session": sample_sessions,

        "label_end": label_end.to_numpy(
            dtype="datetime64[ns]"
        ),

        "y_return": y_return.to_numpy(dtype=np.float32),

        "y_class": y_class.to_numpy(dtype=np.float32),

        "horizons": np.array(HORIZONS)
    }

    return dataset


# 4. Reconstruct windows for a given window size

def materialize_windows(dataset, window_size):

    sample_ids = np.flatnonzero(
        dataset["available_history"] >= window_size
    )

    end_indices = dataset["end_idx"][sample_ids]

    offsets = np.arange(window_size - 1, -1, -1)

    indices = (
        end_indices[:, None] - offsets[None, :]
    )

    assert (indices >= 0).all()

    X = dataset["feature_values"][indices]

    y_return = dataset["y_return"][sample_ids]

    y_class = dataset["y_class"][sample_ids]

    # Verify that all candles belong to the same session

    window_sessions = dataset["feature_session"][indices]

    expected_sessions = dataset["session"][sample_ids]

    assert (
        window_sessions == expected_sessions[:, None]
    ).all()

    # Verify exact timestamps and temporal causality

    expected_times = (
        dataset["signal_time"][sample_ids, None]
        - offsets[None, :] * np.timedelta64(5, "m")
    )

    actual_times = dataset["feature_bar_end"][indices]

    assert np.array_equal(
        actual_times,
        expected_times
    )

    assert np.isfinite(X).all()

    assert X.shape == (
        len(sample_ids),
        window_size,
        len(FEATURES)
    )

    assert y_return.shape == (len(sample_ids), 3)

    assert y_class.shape == (len(sample_ids), 3)

    return X, y_return, y_class


# 5. Save without overwriting existing experiments

def save_dataset(path, dataset):

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("xb") as file:

        np.savez_compressed(file, **dataset)


# 6. Main

if __name__ == "__main__":

    if OUTPUT_DEV.exists() or OUTPUT_HOLDOUT.exists():

        raise FileExistsError(
            "V5 dataset already exists"
        )

    features, labels = load_data()

    # Chronological separation by trading session

    development = build_partition(
        features[
            features["session"] < HOLDOUT_START
        ],
        labels[
            labels["session"] < HOLDOUT_START
        ]
    )

    holdout = build_partition(
        features[
            features["session"] >= HOLDOUT_START
        ],
        labels[
            labels["session"] >= HOLDOUT_START
        ]
    )

    # Verify no overlap between partitions

    assert (
        development["session"].max()
        < holdout["session"].min()
    )

    assert (
        development["label_end"].max()
        < holdout["signal_time"].min()
    )

    print("\n========== V5 DATASET REPORT ==========")

    print("Features:", len(FEATURES))

    print("Horizons:", HORIZONS)

    print(
        "Development sessions:",
        len(np.unique(development["session"]))
    )

    print(
        "Holdout sessions:",
        len(np.unique(holdout["session"]))
    )

    print("\n========== DEVELOPMENT WINDOWS ==========")

    for window in WINDOW_SIZES:

        X, y_reg, y_cls = materialize_windows(
            development,
            window
        )

        print(f"\nWindow size: {window}")

        print("X shape:", X.shape)
        print("y_return shape:", y_reg.shape)
        print("y_class shape:", y_cls.shape)

    # Verify holdout window structure without displaying targets

    for window in WINDOW_SIZES:

        materialize_windows(holdout, window)

    # PyTorch compatibility check

    X, y_reg, y_cls = materialize_windows(
        development,
        24
    )

    X_tensor = torch.from_numpy(X)

    y_reg_tensor = torch.from_numpy(y_reg)

    y_cls_tensor = torch.from_numpy(y_cls)

    print("\n========== PYTORCH TEST ==========")

    print("X:", X_tensor.shape, X_tensor.dtype)

    print("Regression:", y_reg_tensor.shape)

    print("Classification:", y_cls_tensor.shape)

    print("\nAll dataset verification tests passed.")

    save_dataset(OUTPUT_DEV, development)

    save_dataset(OUTPUT_HOLDOUT, holdout)

    print("\nDatasets saved:")

    print(OUTPUT_DEV)
    print(OUTPUT_HOLDOUT)
