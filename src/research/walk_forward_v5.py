
from pathlib import Path

import numpy as np


# 1. Configuration

DATA = Path("data/processed/intel_development_v5.npz")

WINDOW_SIZES = [12, 16, 24, 32]

COMMON_WINDOW = max(WINDOW_SIZES)

INITIAL_TRAIN = 200
EARLY_STOP_SIZE = 30
VALIDATION_SIZE = 60
N_FOLDS = 4


# 2. Load development dataset only

def load_development():

    with np.load(DATA, allow_pickle=False) as file:

        data = {
            key: file[key]
            for key in file.files
        }

    return data


# 3. Create chronological folds

def create_folds(data):

    sessions = np.unique(data["session"])

    assert len(sessions) == (
        INITIAL_TRAIN + N_FOLDS * VALIDATION_SIZE
    )

    folds = []

    for i in range(N_FOLDS):

        train_end = INITIAL_TRAIN + i * VALIDATION_SIZE

        fit_end = train_end - EARLY_STOP_SIZE

        val_end = train_end + VALIDATION_SIZE

        fold = {
            "fold_id": i + 1,
            "train_sessions": sessions[:fit_end],
            "early_stop_sessions": sessions[fit_end:train_end],
            "val_sessions": sessions[train_end:val_end]
        }

        folds.append(fold)

    return folds


# 4. Select samples for a given period

def select_samples(data, sessions, minimum_history):

    mask = (
        np.isin(data["session"], sessions)
        & (data["available_history"] >= minimum_history)
    )

    sample_ids = np.flatnonzero(mask)

    assert len(sample_ids) > 0

    return sample_ids


# 5. Reconstruct historical window indices

def get_window_indices(data, sample_ids, window_size):

    end_indices = data["end_idx"][sample_ids]

    offsets = np.arange(window_size - 1, -1, -1)

    indices = (
        end_indices[:, None] - offsets[None, :]
    )

    assert (indices >= 0).all()

    # Verify that all candles belong to the same session

    assert (
        data["feature_session"][indices]
        == data["session"][sample_ids, None]
    ).all()

    # Verify temporal continuity and causality

    expected_times = (
        data["signal_time"][sample_ids, None]
        - offsets[None, :] * np.timedelta64(5, "m")
    )

    assert np.array_equal(
        data["feature_bar_end"][indices],
        expected_times
    )

    return indices


# 6. Fit scaler exclusively on training candles

def fit_scaler(data, train_indices):

    # Avoid counting overlapping candles repeatedly

    unique_indices = np.unique(train_indices)

    values = data["feature_values"][
        unique_indices
    ].astype(np.float64)

    mean = values.mean(axis=0)

    std = values.std(axis=0)

    # Avoid division by zero

    std = np.where(std < 1e-8, 1.0, std)

    return {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32)
    }


# 7. Build normalized arrays

def build_arrays(data, sample_ids, indices, scaler):

    X = data["feature_values"][indices]

    X = (
        X - scaler["mean"]
    ) / scaler["std"]

    X = X.astype(np.float32)

    y_return = data["y_return"][sample_ids]

    y_class = data["y_class"][sample_ids]

    assert np.isfinite(X).all()

    assert np.isfinite(y_return).all()

    assert np.isfinite(y_class).all()

    assert np.isin(y_class, [0, 1]).all()

    return {
        "X": X,
        "y_return": y_return,
        "y_class": y_class,
        "sample_ids": sample_ids,
        "signal_time": data["signal_time"][sample_ids],
        "session": data["session"][sample_ids]
    }


# 8. Verify split boundaries

def verify_boundary(data, previous_ids, next_indices):

    last_label_end = data["label_end"][
        previous_ids
    ].max()

    first_next_feature = data["feature_bar_end"][
        next_indices
    ].min()

    # Previous targets must be fully known before
    # the next period's intraday input windows

    assert last_label_end < first_next_feature, (
        "Temporal leakage detected"
    )


# 9. Prepare one fold for one window size

def prepare_fold(data, fold, window_size):

    assert window_size in WINDOW_SIZES

    train_ids = select_samples(
        data,
        fold["train_sessions"],
        window_size
    )

    # Use common decision times across configurations

    early_ids = select_samples(
        data,
        fold["early_stop_sessions"],
        COMMON_WINDOW
    )

    val_ids = select_samples(
        data,
        fold["val_sessions"],
        COMMON_WINDOW
    )

    train_indices = get_window_indices(
        data, train_ids, window_size
    )

    early_indices = get_window_indices(
        data, early_ids, window_size
    )

    val_indices = get_window_indices(
        data, val_ids, window_size
    )

    # Verify that partitions do not overlap

    assert len(
        np.intersect1d(train_ids, early_ids)
    ) == 0

    assert len(
        np.intersect1d(train_ids, val_ids)
    ) == 0

    assert len(
        np.intersect1d(early_ids, val_ids)
    ) == 0

    verify_boundary(
        data,
        train_ids,
        early_indices
    )

    verify_boundary(
        data,
        early_ids,
        val_indices
    )

    # Fit scaler on training data only

    scaler = fit_scaler(
        data,
        train_indices
    )

    train = build_arrays(
        data,
        train_ids,
        train_indices,
        scaler
    )

    early_stop = build_arrays(
        data,
        early_ids,
        early_indices,
        scaler
    )

    validation = build_arrays(
        data,
        val_ids,
        val_indices,
        scaler
    )

    return {
        "train": train,
        "early_stop": early_stop,
        "validation": validation,
        "scaler": scaler
    }


# 10. Display fold information

def display_period(name, sessions):

    print(
        f"{name}: "
        f"{str(sessions[0])[:10]} -> "
        f"{str(sessions[-1])[:10]} "
        f"({len(sessions)} sessions)"
    )


# 11. Main

if __name__ == "__main__":

    data = load_development()

    folds = create_folds(data)

    print("\n========== WALK-FORWARD V5 ==========")

    print("Number of folds:", len(folds))

    print("Window sizes:", WINDOW_SIZES)

    print("Common validation history:", COMMON_WINDOW)

    for fold in folds:

        print(f"\n========== FOLD {fold['fold_id']} ==========")

        display_period(
            "Train",
            fold["train_sessions"]
        )

        display_period(
            "Early stopping",
            fold["early_stop_sessions"]
        )

        display_period(
            "Validation",
            fold["val_sessions"]
        )

        reference_val_ids = None
        reference_early_ids = None

        for window in WINDOW_SIZES:

            prepared = prepare_fold(
                data,
                fold,
                window
            )

            train = prepared["train"]
            early = prepared["early_stop"]
            val = prepared["validation"]

            # Verify common validation samples

            if reference_val_ids is None:

                reference_val_ids = val["sample_ids"]
                reference_early_ids = early["sample_ids"]

            else:

                assert np.array_equal(
                    reference_val_ids,
                    val["sample_ids"]
                )

                assert np.array_equal(
                    reference_early_ids,
                    early["sample_ids"]
                )

            print(f"\nWindow size: {window}")

            print("Train X:", train["X"].shape)

            print("Early stopping X:", early["X"].shape)

            print("Validation X:", val["X"].shape)

            print(
                "Validation sessions with samples:",
                len(np.unique(val["session"]))
            )

            print(
                "Normalized train finite:",
                np.isfinite(train["X"]).all()
            )

    print("\nAll walk-forward verification tests passed.")

    print("Common validation samples verified.")

    print("Holdout dataset was not loaded.")
