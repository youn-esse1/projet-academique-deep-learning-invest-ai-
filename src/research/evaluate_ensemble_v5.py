
import json
from pathlib import Path

import numpy as np
import pandas as pd
import optuna

from src.research.train_engine_v5 import (
    compute_metrics,
    evaluate_baseline
)

from src.research.optimize_models_v5 import (
    calculate_score,
    aggregate_scores
)

from src.research.walk_forward_v5 import (
    load_development,
    create_folds,
    prepare_fold,
    WINDOW_SIZES
)


# 1. Configuration

ROOT = Path("results/experiments/v5/tuning")

HORIZONS = [15, 30, 60]

ARCHITECTURES = ["TCN", "GRU"]


# 2. Find latest completed optimization

def find_latest_run():

    runs = [
        folder
        for folder in ROOT.iterdir()
        if folder.is_dir()
        and (folder / "best_tcn.json").exists()
        and (folder / "best_gru.json").exists()
    ]

    if not runs:
        raise FileNotFoundError("No completed tuning run")

    return sorted(runs)[-1].resolve()


# 3. Load and verify best trials

def load_best_trial(root, architecture):

    name = architecture.lower()

    with (root / f"best_{name}.json").open() as file:

        best = json.load(file)

    study = optuna.load_study(
        study_name=f"invest_ai_v5_{architecture}",
        storage=f"sqlite:///{root / 'optuna.db'}"
    )

    assert study.best_trial.number == best["trial_number"]

    assert np.isclose(
        study.best_value,
        best["objective"]
    )

    print(f"\n========== BEST {architecture} ==========")

    print("Total trials:", len(study.trials))

    print("Trial states:")

    print(
        study.trials_dataframe()["state"].value_counts()
    )

    print(json.dumps(best, indent=4))

    return best


# 4. Load out-of-fold predictions

def load_predictions(root, best, fold_id):

    architecture = best["architecture"].lower()

    trial = best["trial_number"]

    path = (
        root
        / architecture
        / f"trial_{trial:04d}"
        / f"fold_{fold_id}"
        / "validation_predictions.csv"
    )

    predictions = pd.read_csv(path)

    predictions = predictions.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    assert not predictions["sample_id"].duplicated().any()

    return predictions


# 5. Extract targets and predictions

def extract_arrays(df):

    return {

        "actual_returns": df[
            [f"actual_return_{h}m" for h in HORIZONS]
        ].to_numpy(),

        "actual_classes": df[
            [f"actual_class_{h}m" for h in HORIZONS]
        ].to_numpy(),

        "predicted_returns": df[
            [f"predicted_return_{h}m" for h in HORIZONS]
        ].to_numpy(),

        "probabilities": df[
            [f"probability_{h}m" for h in HORIZONS]
        ].to_numpy()
    }


# 6. Verify identical evaluation samples

def verify_predictions(df, arrays, validation):

    np.testing.assert_array_equal(
        df["sample_id"].to_numpy(),
        validation["sample_ids"]
    )

    timestamps = pd.to_datetime(
        df["signal_time"],
        utc=True
    ).to_numpy(dtype="datetime64[ns]")

    np.testing.assert_array_equal(
        timestamps,
        validation["signal_time"]
    )

    np.testing.assert_allclose(
        arrays["actual_returns"],
        validation["y_return"],
        rtol=1e-6,
        atol=1e-8
    )

    np.testing.assert_array_equal(
        arrays["actual_classes"],
        validation["y_class"]
    )

    assert np.isfinite(
        arrays["predicted_returns"]
    ).all()

    probabilities = arrays["probabilities"]

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()


# 7. Measure error correlation

def correlation(x, y):

    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")

    return float(np.corrcoef(x, y)[0, 1])


def error_correlations(tcn, gru):

    results = {}

    for i, horizon in enumerate(HORIZONS):

        tcn_reg_error = (
            tcn["predicted_returns"][:, i]
            - tcn["actual_returns"][:, i]
        )

        gru_reg_error = (
            gru["predicted_returns"][:, i]
            - gru["actual_returns"][:, i]
        )

        tcn_cls_error = (
            tcn["probabilities"][:, i]
            - tcn["actual_classes"][:, i]
        )

        gru_cls_error = (
            gru["probabilities"][:, i]
            - gru["actual_classes"][:, i]
        )

        results[horizon] = {

            "regression": correlation(
                tcn_reg_error,
                gru_reg_error
            ),

            "classification": correlation(
                tcn_cls_error,
                gru_cls_error
            )
        }

    return results


# 8. Main

if __name__ == "__main__":

    root = find_latest_run()

    print("Selected tuning run:", root)

    best_tcn = load_best_trial(root, "TCN")

    best_gru = load_best_trial(root, "GRU")

    # Development data only

    data = load_development()

    folds = create_folds(data)

    all_scores = {
        "TCN": [],
        "GRU": [],
        "ENSEMBLE": []
    }

    all_correlations = []

    for fold in folds:

        fold_id = fold["fold_id"]

        # Reconstruct the exact baseline used by Optuna

        prepared = prepare_fold(
            data,
            fold,
            min(WINDOW_SIZES)
        )

        validation = prepared["validation"]

        baseline = evaluate_baseline(
            prepared["train"],
            validation
        )

        # Load predictions from the best models

        tcn_df = load_predictions(
            root, best_tcn, fold_id
        )

        gru_df = load_predictions(
            root, best_gru, fold_id
        )

        tcn = extract_arrays(tcn_df)

        gru = extract_arrays(gru_df)

        verify_predictions(
            tcn_df, tcn, validation
        )

        verify_predictions(
            gru_df, gru, validation
        )

        # Equal-weight ensemble

        ensemble_returns = (
            0.5 * tcn["predicted_returns"]
            + 0.5 * gru["predicted_returns"]
        )

        ensemble_probabilities = (
            0.5 * tcn["probabilities"]
            + 0.5 * gru["probabilities"]
        )

        predictions = {

            "TCN": (
                tcn["predicted_returns"],
                tcn["probabilities"]
            ),

            "GRU": (
                gru["predicted_returns"],
                gru["probabilities"]
            ),

            "ENSEMBLE": (
                ensemble_returns,
                ensemble_probabilities
            )
        }

        print(f"\n========== FOLD {fold_id} ==========")

        print("Common samples:", len(tcn_df))

        for name, (returns, probabilities) in predictions.items():

            metrics = compute_metrics(
                validation["y_return"],
                validation["y_class"],
                returns,
                probabilities
            )

            score = calculate_score(
                metrics,
                baseline
            )

            all_scores[name].append(score)

            print(f"{name:10s}: {score:+.6f}")

        correlations = error_correlations(
            tcn,
            gru
        )

        all_correlations.append(correlations)

        print("\nError correlations:")

        for horizon, values in correlations.items():

            print(
                f"{horizon}m | "
                f"Regression: {values['regression']:.4f} | "
                f"Classification: "
                f"{values['classification']:.4f}"
            )

    # Verify original tuning scores

    np.testing.assert_allclose(
        all_scores["TCN"],
        best_tcn["fold_scores"],
        atol=1e-6,
        rtol=0
    )

    np.testing.assert_allclose(
        all_scores["GRU"],
        best_gru["fold_scores"],
        atol=1e-6,
        rtol=0
    )

    print("\n========== FINAL ENSEMBLE COMPARISON ==========")

    for name, scores in all_scores.items():

        print(f"\n{name}")

        print("Fold scores:", np.round(scores, 6))

        print("Mean score:", np.mean(scores))

        print("Std score:", np.std(scores))

        print(
            "Final objective:",
            aggregate_scores(scores)
        )

    print("\n========== MEAN ERROR CORRELATIONS ==========")

    for horizon in HORIZONS:

        for task in ["regression", "classification"]:

            values = [
                fold[horizon][task]
                for fold in all_correlations
            ]

            print(
                f"{horizon}m | {task}: "
                f"{np.nanmean(values):.4f}"
            )

    print("\nOriginal tuning scores verified.")

    print("Holdout dataset was not loaded.")
