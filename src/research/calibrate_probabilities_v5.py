
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss


# 1. Configuration

ROOT = Path("results/experiments/v5/ensemble")

OUTPUT = Path("results/experiments/v5/calibration")

HORIZONS = [15, 30, 60]

EPS = 1e-6


# 2. Load ensemble predictions

def load_predictions():

    runs = sorted([
        folder for folder in ROOT.iterdir()
        if folder.is_dir()
        and (folder / "ensemble_oof_predictions.csv").exists()
        and (folder / "ensemble_summary.json").exists()
    ])

    if not runs:
        raise FileNotFoundError("No ensemble results found")

    root = runs[-1].resolve()

    df = pd.read_csv(
        root / "ensemble_oof_predictions.csv"
    )

    df["signal_time"] = pd.to_datetime(
        df["signal_time"],
        utc=True
    )

    df = df.sort_values(
        "signal_time"
    ).reset_index(drop=True)

    assert not df["sample_id"].duplicated().any()

    assert sorted(df["fold_id"].unique()) == [1, 2, 3, 4]

    for horizon in HORIZONS:

        p = df[f"equal_probability_{horizon}m"]

        y = df[f"actual_class_{horizon}m"]

        assert np.isfinite(p).all()
        assert p.between(0, 1).all()

        assert y.isin([0, 1]).all()

        expected = (
            0.5 * df[f"tcn_probability_{horizon}m"]
            + 0.5 * df[f"gru_probability_{horizon}m"]
        )

        np.testing.assert_allclose(
            p, expected,
            rtol=1e-6,
            atol=1e-8
        )

    print("Source ensemble:", root)
    print("Total OOF predictions:", len(df))

    return df, root


# 3. Fit logistic calibrator

def fit_calibrator(probabilities, targets):

    probabilities = np.asarray(probabilities)

    targets = np.asarray(targets)

    identity = {
        "method": "identity",
        "a": 1.0,
        "b": 0.0
    }

    if len(np.unique(targets)) < 2:
        return identity

    X = logit(
        np.clip(probabilities, EPS, 1 - EPS)
    ).reshape(-1, 1)

    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000
    )

    model.fit(X, targets)

    a = float(model.coef_[0, 0])
    b = float(model.intercept_[0])

    # Avoid reversing the ranking of predictions

    if a <= 0:
        return identity

    return {
        "method": "platt",
        "a": a,
        "b": b
    }


# 4. Apply calibration

def calibrate(probabilities, parameters):

    probabilities = np.asarray(probabilities)

    if parameters["method"] == "identity":
        return probabilities.copy()

    z = logit(
        np.clip(probabilities, EPS, 1 - EPS)
    )

    calibrated = expit(
        parameters["a"] * z
        + parameters["b"]
    )

    assert np.isfinite(calibrated).all()

    assert (
        (calibrated >= 0)
        & (calibrated <= 1)
    ).all()

    return calibrated


# 5. Compute calibration metrics

def evaluate(targets, probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    return {
        "brier": float(
            brier_score_loss(targets, probabilities)
        ),

        "log_loss": float(
            log_loss(
                targets,
                np.clip(probabilities, EPS, 1 - EPS),
                labels=[0, 1]
            )
        )
    }


# 6. Chronological calibration

def walk_forward_calibration(df):

    reports = []
    predictions = []

    for fold in [1, 2, 3, 4]:

        current = df.loc[
            df["fold_id"] == fold
        ].copy()

        historical = df.loc[
            df["fold_id"] < fold
        ]

        if not historical.empty:

            assert (
                historical["signal_time"].max()
                + pd.Timedelta(minutes=60)
                < current["signal_time"].min()
            )

        print(f"\n========== FOLD {fold} ==========")

        print("Calibration training samples:", len(historical))
        print("Evaluation samples:", len(current))

        for horizon in HORIZONS:

            probability_column = (
                f"equal_probability_{horizon}m"
            )

            target_column = (
                f"actual_class_{horizon}m"
            )

            raw = current[
                probability_column
            ].to_numpy()

            targets = current[
                target_column
            ].to_numpy()

            if historical.empty:

                # Fold 1: no previous OOF predictions

                parameters = {
                    "method": "identity",
                    "a": 1.0,
                    "b": 0.0
                }

            else:

                parameters = fit_calibrator(
                    historical[probability_column],
                    historical[target_column]
                )

            calibrated = calibrate(
                raw,
                parameters
            )

            current[
                f"calibrated_probability_{horizon}m"
            ] = calibrated

            raw_metrics = evaluate(targets, raw)

            calibrated_metrics = evaluate(
                targets,
                calibrated
            )

            reports.append({
                "fold_id": fold,
                "horizon": horizon,
                "method": parameters["method"],
                "a": parameters["a"],
                "b": parameters["b"],
                "positive_ratio": targets.mean(),
                "mean_raw_probability": raw.mean(),
                "mean_calibrated_probability": calibrated.mean(),
                "raw_brier": raw_metrics["brier"],
                "calibrated_brier": calibrated_metrics["brier"],
                "raw_log_loss": raw_metrics["log_loss"],
                "calibrated_log_loss": calibrated_metrics["log_loss"]
            })

            print(
                f"{horizon}m | "
                f"Brier: {raw_metrics['brier']:.6f}"
                f" -> {calibrated_metrics['brier']:.6f} | "
                f"Log loss: {raw_metrics['log_loss']:.6f}"
                f" -> {calibrated_metrics['log_loss']:.6f}"
            )

        predictions.append(current)

    return (
        pd.DataFrame(reports),
        pd.concat(predictions, ignore_index=True)
    )


# 7. Select calibration method

def select_method(report):

    # Fold 1 has no calibration training period

    evaluation = report.loc[
        report["fold_id"] > 1
    ]

    columns = [
        "raw_brier",
        "calibrated_brier",
        "raw_log_loss",
        "calibrated_log_loss"
    ]

    fold_means = evaluation.groupby(
        "fold_id"
    )[columns].mean()

    means = fold_means.mean()

    improved_folds = int(
        (
            fold_means["calibrated_log_loss"]
            < fold_means["raw_log_loss"]
        ).sum()
    )

    use_calibration = bool(
        means["calibrated_brier"] < means["raw_brier"]
        and means["calibrated_log_loss"] < means["raw_log_loss"]
        and improved_folds >= 2
    )

    print("\n========== CALIBRATION COMPARISON ==========")

    print(fold_means.to_string())

    print("\nMean metrics:")

    print(means.to_string())

    print("\nImproved folds:", improved_folds, "/ 3")

    print(
        "Selected method:",
        "Platt Scaling" if use_calibration
        else "Raw probabilities"
    )

    return use_calibration, means.to_dict()


# 8. Fit final calibrators on development only

def fit_final_calibrators(df, use_calibration):

    calibrators = {}

    for horizon in HORIZONS:

        if use_calibration:

            parameters = fit_calibrator(
                df[f"equal_probability_{horizon}m"],
                df[f"actual_class_{horizon}m"]
            )

        else:

            parameters = {
                "method": "identity",
                "a": 1.0,
                "b": 0.0
            }

        calibrators[str(horizon)] = parameters

    return calibrators


# 9. Main

if __name__ == "__main__":

    data, source = load_predictions()

    report, predictions = walk_forward_calibration(data)

    use_calibration, metrics = select_method(report)

    final_calibrators = fit_final_calibrators(
        data,
        use_calibration
    )

    # Prepare predictions for future strategy optimization

    for horizon in HORIZONS:

        source_column = (
            f"calibrated_probability_{horizon}m"
            if use_calibration
            else f"equal_probability_{horizon}m"
        )

        predictions[
            f"strategy_probability_{horizon}m"
        ] = predictions[source_column]

        predictions[
            f"strategy_return_{horizon}m"
        ] = predictions[
            f"equal_return_{horizon}m"
        ]

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    folder = OUTPUT / run_id

    folder.mkdir(
        parents=True,
        exist_ok=False
    )

    report.to_csv(
        folder / "calibration_report.csv",
        index=False
    )

    predictions.to_csv(
        folder / "strategy_oof_predictions.csv",
        index=False
    )

    summary = {
        "source_ensemble_run": str(source),
        "tcn_weight": 0.5,
        "gru_weight": 0.5,
        "use_calibration": use_calibration,
        "development_metrics": metrics,
        "calibrators": final_calibrators
    }

    with (folder / "calibration_config.json").open("x") as file:

        json.dump(summary, file, indent=4)

    print("\n========== FINAL CALIBRATORS ==========")

    print(json.dumps(final_calibrators, indent=4))

    print("\nResults saved to:", folder)

    print("Holdout dataset was not loaded.")
