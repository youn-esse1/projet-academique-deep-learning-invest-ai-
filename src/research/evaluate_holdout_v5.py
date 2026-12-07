
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from src.ml.models_v5 import TCNV5, GRUV5

from src.research.train_engine_v5 import (
    predict,
    compute_metrics,
    evaluate_baseline
)

from src.research.optimize_models_v5 import calculate_score

from src.research.walk_forward_v5 import (
    load_development,
    select_samples,
    get_window_indices,
    build_arrays
)


# 1. Frozen configuration

MODEL_DIR = Path(
    "results/experiments/v5/final_models/"
    "20261127T040641047972Z"
)

HOLDOUT = Path(
    "data/processed/intel_holdout_v5.npz"
)

OUTPUT = Path(
    "results/experiments/v5/holdout_evaluation"
)

HORIZONS = [15, 30, 60]

ARCHITECTURES = {
    "TCN": TCNV5,
    "GRU": GRUV5
}


# 2. Verify artifact integrity

def sha256(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def load_frozen_manifest():

    manifest = json.loads(
        (MODEL_DIR / "manifest.json").read_text()
    )

    assert manifest["version"] == "V5"

    assert manifest["ticker"] == "INTC"

    assert manifest["strategy"] == "cash"

    assert manifest["ensemble_weights"] == {
        "TCN": 0.5,
        "GRU": 0.5
    }

    assert manifest["required_window"] == 16

    protocol = manifest["holdout_protocol"]

    assert protocol["refit_after_holdout"] is False
    assert protocol["retune_after_holdout"] is False

    for horizon in HORIZONS:

        assert manifest["calibrators"][
            str(horizon)
        ]["method"] == "identity"

    for name, config in manifest["models"].items():

        path = MODEL_DIR / config["checkpoint"]

        assert sha256(path) == config["sha256"]

        print(f"{name} checkpoint SHA-256: VERIFIED")

    return manifest


# 3. Load final holdout dataset

def load_holdout(manifest):

    with np.load(
        HOLDOUT,
        allow_pickle=False
    ) as file:

        data = {
            key: file[key]
            for key in file.files
        }

    sessions = np.unique(data["session"])

    assert len(sessions) == 78

    assert sessions.min() == np.datetime64(
        "2026-08-07"
    )

    assert sessions.max() == np.datetime64(
        "2026-11-25"
    )

    assert np.datetime64(
        manifest["early_stop_end"]
    ) < sessions.min()

    assert data["feature_names"].tolist() == (
        manifest["feature_names"]
    )

    assert data["horizons"].tolist() == HORIZONS

    print("\n========== HOLDOUT DATASET ==========")

    print("Sessions:", len(sessions))

    print(
        "Period:",
        sessions.min(),
        "->",
        sessions.max()
    )

    return data, sessions


# 4. Construct the statistical baseline
# Using training data only

def prepare_baseline_data(manifest):

    development = load_development()

    sessions = np.unique(
        development["session"]
    )

    training_end = np.datetime64(
        manifest["training_end"]
    )

    train_sessions = sessions[
        sessions <= training_end
    ]

    assert len(train_sessions) == 410

    assert train_sessions.max() < np.datetime64(
        manifest["holdout_start"]
    )

    # Common W12 statistical reference,
    # consistent with the tuning protocol

    sample_ids = select_samples(
        development,
        train_sessions,
        minimum_history=12
    )

    return {
        "y_return": development["y_return"][sample_ids],
        "y_class": development["y_class"][sample_ids]
    }


# 5. Inference with frozen model and scaler

def predict_model(
    name,
    manifest,
    data,
    sample_ids,
    device
):

    config = manifest["models"][name]

    path = MODEL_DIR / config["checkpoint"]

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["architecture"] == name

    assert checkpoint["return_output_scale"] == 100.0

    assert checkpoint["feature_names"] == (
        data["feature_names"].tolist()
    )

    window = checkpoint["window_size"]

    assert window == config["window_size"]

    scaler = {
        "mean": checkpoint["scaler_mean"].numpy(),
        "std": checkpoint["scaler_std"].numpy()
    }

    assert np.isfinite(scaler["mean"]).all()
    assert np.isfinite(scaler["std"]).all()
    assert (scaler["std"] > 0).all()

    # No scaler fitting on holdout

    indices = get_window_indices(
        data,
        sample_ids,
        window
    )

    arrays = build_arrays(
        data,
        sample_ids,
        indices,
        scaler
    )

    model = ARCHITECTURES[name](
        **checkpoint["model_params"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    returns, probabilities = predict(
        model,
        arrays["X"],
        device
    )

    assert returns.shape == (len(sample_ids), 3)

    assert probabilities.shape == (
        len(sample_ids), 3
    )

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    print(f"{name} inference: PASSED")
    print("Input shape:", arrays["X"].shape)

    return returns, probabilities


# 6. Evaluate one decision universe

def evaluate_universe(
    name,
    data,
    sample_ids,
    predictions,
    baseline_data
):

    actual = {
        "y_return": data["y_return"][sample_ids],
        "y_class": data["y_class"][sample_ids]
    }

    baseline = evaluate_baseline(
        baseline_data,
        actual
    )

    metrics = {
        "BASELINE": baseline
    }

    for model_name, (returns, probabilities) in predictions.items():

        metrics[model_name] = compute_metrics(
            actual["y_return"],
            actual["y_class"],
            returns,
            probabilities
        )

    rows = []
    scores = {}

    print(f"\n========== {name} ==========")

    print("Decision samples:", len(sample_ids))

    for model_name, model_metrics in metrics.items():

        score = calculate_score(
            model_metrics,
            baseline
        )

        scores[model_name] = score

        print(f"{model_name:12s}: {score:+.6f}")

        for horizon in HORIZONS:

            rows.append({
                "universe": name,
                "model": model_name,
                "horizon": horizon,
                "samples": len(sample_ids),
                **model_metrics[horizon]
            })

    print("\n========== ENSEMBLE METRICS ==========")

    for horizon in HORIZONS:

        print(f"\nHorizon: {horizon}m")

        for metric in [
            "mae_pp",
            "rmse_pp",
            "average_precision",
            "roc_auc",
            "brier_score",
            "log_loss",
            "positive_ratio"
        ]:

            value = metrics["ENSEMBLE"][horizon][metric]

            reference = baseline[horizon][metric]

            print(
                f"{metric:20s}: "
                f"{value:.6f} | "
                f"Baseline: {reference:.6f}"
            )

    return rows, scores


# 7. Build prediction report

def build_prediction_frame(
    data,
    sample_ids,
    predictions
):

    frame = pd.DataFrame({

        "sample_id": sample_ids,

        "signal_time": pd.to_datetime(
            data["signal_time"][sample_ids],
            utc=True
        ),

        "session": data["session"][sample_ids],

        "available_history":
            data["available_history"][sample_ids]
    })

    for i, horizon in enumerate(HORIZONS):

        frame[f"actual_return_{horizon}m"] = (
            data["y_return"][sample_ids, i]
        )

        frame[f"actual_class_{horizon}m"] = (
            data["y_class"][sample_ids, i]
        )

        for name, (returns, probabilities) in predictions.items():

            prefix = name.lower()

            frame[f"{prefix}_return_{horizon}m"] = (
                returns[:, i]
            )

            frame[f"{prefix}_probability_{horizon}m"] = (
                probabilities[:, i]
            )

    assert not frame["signal_time"].duplicated().any()

    return frame


# 8. Economic signal diagnostics

def signal_diagnostics(frame):

    rows = []

    print("\n========== HOLDOUT SIGNAL DIAGNOSTICS ==========")

    for horizon in HORIZONS:

        returns = frame[
            f"ensemble_return_{horizon}m"
        ]

        probabilities = frame[
            f"ensemble_probability_{horizon}m"
        ]

        actual = frame[
            f"actual_return_{horizon}m"
        ]

        row = {
            "horizon": horizon,

            "positive_predicted_returns": int(
                (returns > 0).sum()
            ),

            "mean_predicted_return_pct": float(
                returns.mean() * 100
            ),

            "max_predicted_return_pct": float(
                returns.max() * 100
            ),

            "mean_actual_return_pct": float(
                actual.mean() * 100
            ),

            "regression_ic": returns.corr(
                actual,
                method="spearman"
            ),

            "probability_ic": probabilities.corr(
                actual,
                method="spearman"
            )
        }

        rows.append(row)

    result = pd.DataFrame(rows)

    print(result.round(6).to_string(index=False))

    return result


# 9. Frozen strategy outcome

def evaluate_cash_policy(manifest):

    assert manifest["strategy"] == "cash"

    capital = manifest["initial_capital"]

    # Deterministic outcome of a no-trade policy.
    # Not a minute-by-minute execution replay.

    result = {
        "strategy": "cash",
        "initial_capital": capital,
        "final_equity": capital,
        "trades": 0,
        "net_pnl": 0.0,
        "return_pct": 0.0,
        "max_drawdown_pct": 0.0
    }

    print("\n========== FROZEN STRATEGY ==========")

    print(json.dumps(result, indent=4))

    return result


# 10. Main

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    # Verify configuration before opening holdout

    manifest = load_frozen_manifest()

    baseline_data = prepare_baseline_data(
        manifest
    )

    data, sessions = load_holdout(
        manifest
    )

    primary_window = manifest[
        "holdout_protocol"
    ]["primary_window"]

    secondary_window = manifest[
        "holdout_protocol"
    ]["secondary_window"]

    sample_ids = select_samples(
        data,
        sessions,
        primary_window
    )

    print("\nPrimary decisions:", len(sample_ids))

    # Frozen TCN and GRU predictions

    predictions = {}

    for name in ARCHITECTURES:

        predictions[name] = predict_model(
            name,
            manifest,
            data,
            sample_ids,
            device
        )

    tcn_returns, tcn_probabilities = (
        predictions["TCN"]
    )

    gru_returns, gru_probabilities = (
        predictions["GRU"]
    )

    predictions["ENSEMBLE"] = (

        0.5 * tcn_returns
        + 0.5 * gru_returns,

        0.5 * tcn_probabilities
        + 0.5 * gru_probabilities
    )

    # Primary evaluation: expanded W16 universe

    primary_rows, primary_scores = (
        evaluate_universe(
            "PRIMARY_W16",
            data,
            sample_ids,
            predictions,
            baseline_data
        )
    )

    # Secondary evaluation: original W32 universe

    mask = (
        data["available_history"][sample_ids]
        >= secondary_window
    )

    secondary_ids = sample_ids[mask]

    secondary_predictions = {

        name: (
            returns[mask],
            probabilities[mask]
        )

        for name, (returns, probabilities)
        in predictions.items()
    }

    secondary_rows, secondary_scores = (
        evaluate_universe(
            "SECONDARY_W32",
            data,
            secondary_ids,
            secondary_predictions,
            baseline_data
        )
    )

    frame = build_prediction_frame(
        data,
        sample_ids,
        predictions
    )

    diagnostics = signal_diagnostics(frame)

    financial_result = evaluate_cash_policy(
        manifest
    )

    # Save all results in a separate experiment

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    folder = OUTPUT / run_id

    folder.mkdir(parents=True, exist_ok=False)

    pd.DataFrame(
        primary_rows + secondary_rows
    ).to_csv(
        folder / "predictive_metrics.csv",
        index=False
    )

    frame.to_csv(
        folder / "holdout_predictions.csv",
        index=False
    )

    diagnostics.to_csv(
        folder / "signal_diagnostics.csv",
        index=False
    )

    (folder / "frozen_manifest.json").write_bytes(
        (MODEL_DIR / "manifest.json").read_bytes()
    )

    summary = {

        "source_models": str(MODEL_DIR.resolve()),

        "manifest_sha256": sha256(
            MODEL_DIR / "manifest.json"
        ),

        "holdout_sha256": sha256(HOLDOUT),

        "holdout_sessions": len(sessions),

        "primary_samples": len(sample_ids),

        "secondary_samples": len(secondary_ids),

        "primary_scores": primary_scores,

        "secondary_scores": secondary_scores,

        "financial_result": financial_result,

        "models_retrained": False,

        "configuration_modified": False
    }

    with (folder / "summary.json").open("x") as file:

        json.dump(summary, file, indent=4)

    print("\n========== FINAL HOLDOUT SUMMARY ==========")

    print("Primary W16 scores:")

    print(json.dumps(primary_scores, indent=4))

    print("\nSecondary W32 scores:")

    print(json.dumps(secondary_scores, indent=4))

    print("\nResults saved to:", folder)

    print("No model was retrained.")
    print("No hyperparameter was modified.")
    print("Official portfolio was not modified.")
