
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from evaluate_ensemble_v5 import (
    find_latest_run,
    load_best_trial,
    load_predictions,
    extract_arrays,
    verify_predictions,
    correlation
)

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

HORIZONS = [15, 30, 60]

WEIGHTS = np.linspace(0, 1, 11)

OUTPUT = Path("results/experiments/v5/ensemble")


# 2. Load out-of-fold predictions

def load_fold_data(root):

    best_tcn = load_best_trial(root, "TCN")
    best_gru = load_best_trial(root, "GRU")

    data = load_development()
    folds = create_folds(data)

    records = []

    for fold in folds:

        fold_id = fold["fold_id"]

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

        tcn_df = load_predictions(
            root, best_tcn, fold_id
        )

        gru_df = load_predictions(
            root, best_gru, fold_id
        )

        tcn = extract_arrays(tcn_df)
        gru = extract_arrays(gru_df)

        verify_predictions(tcn_df, tcn, validation)
        verify_predictions(gru_df, gru, validation)

        records.append({
            "fold_id": fold_id,
            "validation": validation,
            "baseline": baseline,
            "tcn": tcn,
            "gru": gru,
            "metadata": tcn_df[
                ["sample_id", "signal_time", "session"]
            ].copy()
        })

    return records, best_tcn, best_gru


# 3. Weighted combination

def combine_predictions(record, weight):

    tcn = record["tcn"]
    gru = record["gru"]

    returns = (
        weight * tcn["predicted_returns"]
        + (1 - weight) * gru["predicted_returns"]
    )

    probabilities = (
        weight * tcn["probabilities"]
        + (1 - weight) * gru["probabilities"]
    )

    assert np.isfinite(returns).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    return returns, probabilities


# 4. Evaluate one weight on one fold

def evaluate_weight(record, weight):

    returns, probabilities = combine_predictions(
        record,
        weight
    )

    validation = record["validation"]

    metrics = compute_metrics(
        validation["y_return"],
        validation["y_class"],
        returns,
        probabilities
    )

    return calculate_score(
        metrics,
        record["baseline"]
    )


# 5. Optimize weights on historical folds only

def optimize_weight(records):

    assert len(records) > 0

    candidates = []

    for weight in WEIGHTS:

        scores = [
            evaluate_weight(record, weight)
            for record in records
        ]

        candidates.append({
            "weight": float(weight),
            "objective": aggregate_scores(scores)
        })

    # In case of identical scores,
    # prefer the weight closest to 0.5

    best = max(
        candidates,
        key=lambda x: (
            x["objective"],
            -abs(x["weight"] - 0.5)
        )
    )

    return best


# 6. Verify original individual model scores

def verify_original_scores(records, best_tcn, best_gru):

    tcn_scores = [
        evaluate_weight(record, 1.0)
        for record in records
    ]

    gru_scores = [
        evaluate_weight(record, 0.0)
        for record in records
    ]

    np.testing.assert_allclose(
        tcn_scores,
        best_tcn["fold_scores"],
        atol=1e-6,
        rtol=0
    )

    np.testing.assert_allclose(
        gru_scores,
        best_gru["fold_scores"],
        atol=1e-6,
        rtol=0
    )

    print("\nOriginal model scores verified.")


# 7. Direct prediction correlations

def display_correlations(records):

    print("\n========== PREDICTION CORRELATIONS ==========")

    for i, horizon in enumerate(HORIZONS):

        reg_correlations = []
        cls_correlations = []

        for record in records:

            tcn = record["tcn"]
            gru = record["gru"]

            reg_correlations.append(
                correlation(
                    tcn["predicted_returns"][:, i],
                    gru["predicted_returns"][:, i]
                )
            )

            cls_correlations.append(
                correlation(
                    tcn["probabilities"][:, i],
                    gru["probabilities"][:, i]
                )
            )

        print(
            f"{horizon}m | "
            f"Returns: {np.nanmean(reg_correlations):.4f} | "
            f"Probabilities: {np.nanmean(cls_correlations):.4f}"
        )


# 8. Save ensemble predictions

def build_prediction_frame(record, weight):

    frame = record["metadata"].copy()

    frame["fold_id"] = record["fold_id"]
    frame["tcn_weight"] = weight
    frame["gru_weight"] = 1 - weight

    validation = record["validation"]

    equal_returns, equal_probabilities = (
        combine_predictions(record, 0.5)
    )

    weighted_returns, weighted_probabilities = (
        combine_predictions(record, weight)
    )

    for i, horizon in enumerate(HORIZONS):

        frame[f"actual_return_{horizon}m"] = (
            validation["y_return"][:, i]
        )

        frame[f"actual_class_{horizon}m"] = (
            validation["y_class"][:, i]
        )

        for name in ["tcn", "gru"]:

            frame[f"{name}_return_{horizon}m"] = (
                record[name]["predicted_returns"][:, i]
            )

            frame[f"{name}_probability_{horizon}m"] = (
                record[name]["probabilities"][:, i]
            )

        frame[f"equal_return_{horizon}m"] = (
            equal_returns[:, i]
        )

        frame[f"equal_probability_{horizon}m"] = (
            equal_probabilities[:, i]
        )

        frame[f"weighted_return_{horizon}m"] = (
            weighted_returns[:, i]
        )

        frame[f"weighted_probability_{horizon}m"] = (
            weighted_probabilities[:, i]
        )

    return frame


# 9. Chronological ensemble evaluation

def evaluate_walk_forward(records):

    reports = []
    predictions = []

    print("\n========== ENSEMBLE WALK-FORWARD ==========")

    for i, record in enumerate(records):

        # Fold 1 has no previous validation folds.
        # Use the fixed 50/50 combination.

        if i == 0:

            weight = 0.5

        else:

            historical_folds = records[:i]

            best = optimize_weight(historical_folds)

            weight = best["weight"]

        equal_score = evaluate_weight(record, 0.5)

        weighted_score = evaluate_weight(record, weight)

        report = {
            "fold_id": record["fold_id"],
            "weight_fit_folds": i,
            "tcn_weight": weight,
            "gru_weight": 1 - weight,
            "tcn_score": evaluate_weight(record, 1.0),
            "gru_score": evaluate_weight(record, 0.0),
            "equal_score": equal_score,
            "weighted_score": weighted_score
        }

        reports.append(report)

        predictions.append(
            build_prediction_frame(record, weight)
        )

        print(f"\nFold {record['fold_id']}")

        print("Previous folds used:", i)
        print(f"TCN weight: {weight:.0%}")
        print(f"GRU weight: {1 - weight:.0%}")
        print(f"Equal score: {equal_score:+.6f}")
        print(f"Weighted score: {weighted_score:+.6f}")

    return (
        pd.DataFrame(reports),
        pd.concat(predictions, ignore_index=True)
    )


# 10. Main

if __name__ == "__main__":

    root = find_latest_run()

    print("Selected tuning run:", root)

    records, best_tcn, best_gru = load_fold_data(root)

    verify_original_scores(
        records,
        best_tcn,
        best_gru
    )

    display_correlations(records)

    report, predictions = evaluate_walk_forward(records)

    # Compare on exactly the same evaluation folds.
    # Exclude fold 1, since it has no weight-training period.

    evaluation = report.iloc[1:]

    print("\n========== FAIR COMPARISON ==========")

    print("Evaluation folds: 2, 3, 4")

    objectives = {}

    for column in [
        "tcn_score",
        "gru_score",
        "equal_score",
        "weighted_score"
    ]:

        scores = evaluation[column].to_numpy()

        objectives[column] = aggregate_scores(scores)

        print(
            f"{column:20s}: "
            f"{objectives[column]:+.6f}"
        )

    # Fit a candidate weight using all development folds.
    # This is not an independent evaluation.

    candidate = optimize_weight(records)

    weight = candidate["weight"]

    print("\n========== FINAL CANDIDATE WEIGHTS ==========")

    print(f"TCN: {weight:.0%}")
    print(f"GRU: {1 - weight:.0%}")

    print(
        "Development fitted score:",
        candidate["objective"]
    )

    # Preserve all previous experiments

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    folder = OUTPUT / run_id

    folder.mkdir(parents=True, exist_ok=False)

    report.to_csv(
        folder / "fold_report.csv",
        index=False
    )

    assert not predictions["sample_id"].duplicated().any()

    predictions.to_csv(
        folder / "ensemble_oof_predictions.csv",
        index=False
    )

    summary = {
        "source_tuning_run": str(root),
        "tcn_trial": best_tcn["trial_number"],
        "gru_trial": best_gru["trial_number"],
        "evaluation_folds": [2, 3, 4],
        "objectives": objectives,
        "candidate_tcn_weight": weight,
        "candidate_gru_weight": 1 - weight,
        "development_fitted_score": candidate["objective"]
    }

    with (folder / "ensemble_summary.json").open("x") as file:

        json.dump(summary, file, indent=4)

    print("\nResults saved to:", folder)

    print("Holdout dataset was not loaded.")
