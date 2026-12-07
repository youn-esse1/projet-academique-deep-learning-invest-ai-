
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import optuna
import mlflow

from src.ml.models_v5 import TCNV5, GRUV5

from src.research.train_engine_v5 import (
    TrainConfig,
    seed_everything,
    fit_model,
    predict,
    compute_metrics,
    evaluate_baseline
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

SEED = 42

ARCHITECTURES = {
    "TCN": TCNV5,
    "GRU": GRUV5
}


# 2. Hyperparameter search space

def suggest_parameters(trial, architecture, max_epochs):

    window_size = trial.suggest_categorical(
        "window_size", WINDOW_SIZES
    )

    model_params = {

        "input_size": 19,

        "hidden_size": trial.suggest_categorical(
            "hidden_size", [16, 32, 64, 128]
        ),

        "num_layers": trial.suggest_int(
            "num_layers", 1, 3
        ),

        "dropout": trial.suggest_float(
            "dropout", 0.1, 0.5
        )
    }

    if architecture == "TCN":

        model_params["kernel_size"] = (
            trial.suggest_categorical(
                "kernel_size", [3, 5]
            )
        )

    loss_ratio = trial.suggest_float(
        "loss_ratio",
        0.25,
        4.0,
        log=True
    )

    # Keep the total loss weight constant

    regression_weight = 2 * loss_ratio / (1 + loss_ratio)

    classification_weight = 2 / (1 + loss_ratio)

    config = TrainConfig(

        learning_rate=trial.suggest_float(
            "learning_rate",
            1e-5,
            3e-3,
            log=True
        ),

        weight_decay=trial.suggest_float(
            "weight_decay",
            1e-6,
            1e-2,
            log=True
        ),

        batch_size=trial.suggest_categorical(
            "batch_size",
            [32, 64, 128, 256]
        ),

        regression_weight=regression_weight,

        classification_weight=classification_weight,

        max_epochs=max_epochs,

        patience=5
    )

    return window_size, model_params, config


# 3. Fixed predictive objective

def calculate_score(metrics, baseline):

    horizon_scores = []

    for horizon in HORIZONS:

        model = metrics[horizon]
        reference = baseline[horizon]

        ap_skill = (
            model["average_precision"]
            - reference["average_precision"]
        ) / max(
            1 - reference["average_precision"],
            1e-12
        )

        brier_skill = 1 - (
            model["brier_score"]
            / max(reference["brier_score"], 1e-12)
        )

        rmse_skill = 1 - (
            model["rmse_pp"]
            / max(reference["rmse_pp"], 1e-12)
        )

        score = (
            0.40 * ap_skill
            + 0.35 * brier_skill
            + 0.25 * rmse_skill
        )

        if not np.isfinite(score):

            raise ValueError(
                f"Invalid score at horizon {horizon}"
            )

        horizon_scores.append(score)

    return float(np.mean(horizon_scores))


def aggregate_scores(scores):

    return float(
        np.mean(scores) - 0.25 * np.std(scores)
    )


# 4. Financial diagnostic
# Not a portfolio backtest

def financial_diagnostic(validation, returns, probabilities):

    signals = validation["signal_time"]

    assert np.all(signals[1:] > signals[:-1])

    results = {}

    for i, horizon in enumerate(HORIZONS):

        candidates = np.flatnonzero(
            (probabilities[:, i] >= 0.5)
            & (returns[:, i] > 0)
        )

        selected_returns = []

        next_allowed = signals[0]

        for index in candidates:

            if signals[index] < next_allowed:
                continue

            selected_returns.append(
                validation["y_return"][index, i]
            )

            # Conservative non-overlapping trades
            next_allowed = (
                signals[index]
                + np.timedelta64(horizon, "m")
            )

        results[f"trades_{horizon}m"] = len(
            selected_returns
        )

        results[f"sum_net_returns_pp_{horizon}m"] = (
            float(np.sum(selected_returns) * 100)
        )

        if selected_returns:

            results[f"mean_net_return_pp_{horizon}m"] = (
                float(np.mean(selected_returns) * 100)
            )

    return results


# 5. Save fold predictions and model

def save_fold_artifacts(
    folder,
    validation,
    returns,
    probabilities,
    fitted,
    prepared,
    model_params,
    window_size,
    architecture,
    feature_names
):

    folder.mkdir(parents=True, exist_ok=False)

    predictions = pd.DataFrame({

        "sample_id": validation["sample_ids"],

        "signal_time": pd.to_datetime(
            validation["signal_time"],
            utc=True
        ),

        "session": validation["session"]
    })

    for i, horizon in enumerate(HORIZONS):

        predictions[f"actual_return_{horizon}m"] = (
            validation["y_return"][:, i]
        )

        predictions[f"actual_class_{horizon}m"] = (
            validation["y_class"][:, i]
        )

        predictions[f"predicted_return_{horizon}m"] = (
            returns[:, i]
        )

        predictions[f"probability_{horizon}m"] = (
            probabilities[:, i]
        )

    predictions.to_csv(
        folder / "validation_predictions.csv",
        index=False
    )

    pd.DataFrame(fitted["history"]).to_csv(
        folder / "training_history.csv",
        index=False
    )

    checkpoint = {

        "architecture": architecture,

        "model_params": model_params,

        "window_size": window_size,

        "feature_names": feature_names,

        "horizons": HORIZONS,

        "return_output_scale": 100.0,

        "best_epoch": fitted["best_epoch"],

        "scaler_mean": torch.from_numpy(
            prepared["scaler"]["mean"]
        ),

        "scaler_std": torch.from_numpy(
            prepared["scaler"]["std"]
        ),

        "model_state_dict": {

            key: value.detach().cpu()

            for key, value
            in fitted["model"].state_dict().items()
        }
    }

    torch.save(
        checkpoint,
        folder / "model.pt"
    )


# 6. Optuna objective factory

def create_objective(
    architecture,
    prepared_cache,
    baselines,
    folds,
    device,
    run_folder,
    experiment_id,
    max_epochs,
    feature_names
):

    def objective(trial):

        window_size, model_params, config = (
            suggest_parameters(
                trial,
                architecture,
                max_epochs
            )
        )

        trial_folder = (
            run_folder
            / architecture.lower()
            / f"trial_{trial.number:04d}"
        )

        scores = []

        run = mlflow.start_run(
            experiment_id=experiment_id,
            run_name=f"{architecture}_trial_{trial.number}"
        )

        status = "FAILED"

        try:

            trial.set_user_attr(
                "mlflow_run_id",
                run.info.run_id
            )

            mlflow.log_params({

                **trial.params,

                "architecture": architecture,

                "max_epochs": max_epochs,

                "regression_weight": (
                    config.regression_weight
                ),

                "classification_weight": (
                    config.classification_weight
                ),

                "n_folds": len(folds),

                "seed": SEED,

                "device": str(device)
            })

            for fold in folds:

                fold_id = fold["fold_id"]

                print(
                    f"\n{architecture} | "
                    f"Trial {trial.number} | "
                    f"Fold {fold_id}/{len(folds)}",
                    flush=True
                )

                # Independent initialization for every fold

                seed_everything(SEED + fold_id)

                prepared = prepared_cache[
                    (fold_id, window_size)
                ]

                model = ARCHITECTURES[architecture](
                    **model_params
                )

                fitted = fit_model(
                    model,
                    prepared,
                    config,
                    device,
                    verbose=False
                )

                validation = prepared["validation"]

                returns, probabilities = predict(
                    fitted["model"],
                    validation["X"],
                    device
                )

                metrics = compute_metrics(
                    validation["y_return"],
                    validation["y_class"],
                    returns,
                    probabilities
                )

                baseline = baselines[fold_id]

                score = calculate_score(
                    metrics,
                    baseline
                )

                scores.append(score)

                prefix = f"fold_{fold_id}"

                logs = {

                    f"{prefix}_score": score,

                    f"{prefix}_best_epoch": (
                        fitted["best_epoch"]
                    ),

                    f"{prefix}_best_loss": (
                        fitted["best_loss"]
                    )
                }

                for horizon in HORIZONS:

                    for name, value in metrics[horizon].items():

                        if np.isfinite(value):

                            logs[
                                f"{prefix}_{horizon}m_{name}"
                            ] = value

                    for name, value in baseline[horizon].items():

                        if np.isfinite(value):

                            logs[
                                f"{prefix}_{horizon}m_baseline_{name}"
                            ] = value

                diagnostics = financial_diagnostic(
                    validation,
                    returns,
                    probabilities
                )

                logs.update({

                    f"{prefix}_{name}": value

                    for name, value
                    in diagnostics.items()
                })

                mlflow.log_metrics(logs)

                # Training curves in MLflow

                for row in fitted["history"]:

                    mlflow.log_metrics({

                        f"{prefix}_train_loss": (
                            row["train_loss"]
                        ),

                        f"{prefix}_early_loss": (
                            row["early_loss"]
                        ),

                        f"{prefix}_learning_rate": (
                            row["learning_rate"]
                        )

                    }, step=row["epoch"])

                # Preserve weights and OOF predictions

                fold_folder = (
                    trial_folder / f"fold_{fold_id}"
                )

                save_fold_artifacts(
                    fold_folder,
                    validation,
                    returns,
                    probabilities,
                    fitted,
                    prepared,
                    model_params,
                    window_size,
                    architecture,
                    feature_names
                )

                mlflow.log_artifacts(
                    str(fold_folder),
                    artifact_path=f"fold_{fold_id}"
                )

                partial_score = aggregate_scores(scores)

                mlflow.log_metric(
                    "partial_objective",
                    partial_score,
                    step=fold_id
                )

                trial.set_user_attr(
                    "fold_scores",
                    scores.copy()
                )

                print(
                    f"Fold score: {score:.6f} | "
                    f"Partial objective: {partial_score:.6f} | "
                    f"Best epoch: {fitted['best_epoch']}",
                    flush=True
                )

                del fitted, model

                # Pruning after completed folds

                trial.report(
                    partial_score,
                    step=fold_id - 1
                )

                if (
                    fold_id < len(folds)
                    and trial.should_prune()
                ):

                    mlflow.set_tag(
                        "optuna_state", "PRUNED"
                    )

                    status = "KILLED"

                    raise optuna.TrialPruned()

            final_score = aggregate_scores(scores)

            mlflow.log_metrics({

                "objective": final_score,

                "mean_fold_score": float(
                    np.mean(scores)
                ),

                "std_fold_score": float(
                    np.std(scores)
                )
            })

            mlflow.set_tag(
                "optuna_state", "COMPLETE"
            )

            status = "FINISHED"

            return final_score

        finally:

            mlflow.end_run(status=status)

    return objective


# 7. Prepare common fold data

def prepare_cache(data, folds):

    cache = {}
    baselines = {}

    for fold in folds:

        fold_id = fold["fold_id"]

        for window in WINDOW_SIZES:

            cache[(fold_id, window)] = (
                prepare_fold(
                    data,
                    fold,
                    window
                )
            )

        # Same baseline across all trials
        reference = cache[
            (fold_id, min(WINDOW_SIZES))
        ]

        baselines[fold_id] = evaluate_baseline(
            reference["train"],
            reference["validation"]
        )

        print(f"Fold {fold_id} cached.")

    return cache, baselines


# 8. Create persistent Optuna study

def optimize_architecture(
    architecture,
    objective,
    run_folder,
    n_trials
):

    storage = (
        f"sqlite:///{run_folder / 'optuna.db'}"
    )

    study = optuna.create_study(

        study_name=f"invest_ai_v5_{architecture}",

        storage=storage,

        direction="maximize",

        sampler=optuna.samplers.TPESampler(
            seed=SEED,
            n_startup_trials=8
        ),

        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=8,
            n_warmup_steps=1
        )
    )

    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=1,
        gc_after_trial=True
    )

    study.trials_dataframe().to_csv(
        run_folder / f"{architecture.lower()}_trials.csv",
        index=False
    )

    best = {

        "architecture": architecture,

        "trial_number": study.best_trial.number,

        "objective": study.best_value,

        "parameters": study.best_params,

        "fold_scores": study.best_trial.user_attrs[
            "fold_scores"
        ],

        "mlflow_run_id": study.best_trial.user_attrs[
            "mlflow_run_id"
        ]
    }

    with (
        run_folder / f"best_{architecture.lower()}.json"
    ).open("x") as file:

        json.dump(best, file, indent=4)

    print(f"\n========== BEST {architecture} ==========")

    print(json.dumps(best, indent=4))

    return best


# 9. Main

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials", type=int, default=2
    )

    parser.add_argument(
        "--epochs", type=int, default=5
    )

    args = parser.parse_args()

    assert args.trials > 0
    assert args.epochs > 0

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    run_folder = (ROOT / run_id).resolve()

    run_folder.mkdir(
        parents=True,
        exist_ok=False
    )

    # MLflow local tracking

    tracking_uri = (
        f"sqlite:///{run_folder / 'mlflow.db'}"
    )

    mlflow.set_tracking_uri(tracking_uri)

    experiment_id = mlflow.create_experiment(
        name=f"Invest_AI_V5_{run_id}",
        artifact_location=(
            run_folder / "mlflow_artifacts"
        ).as_uri()
    )

    print("Device:", device)
    print("Results directory:", run_folder)
    print("MLflow tracking URI:", tracking_uri)

    # Development data only

    data = load_development()

    folds = create_folds(data)

    feature_names = data["feature_names"].tolist()

    prepared_cache, baselines = prepare_cache(
        data,
        folds
    )

    best_results = {}

    for architecture in ARCHITECTURES:

        objective = create_objective(
            architecture,
            prepared_cache,
            baselines,
            folds,
            device,
            run_folder,
            experiment_id,
            args.epochs,
            feature_names
        )

        best_results[architecture] = (
            optimize_architecture(
                architecture,
                objective,
                run_folder,
                args.trials
            )
        )

    print("\n========== FINAL TUNING SUMMARY ==========")

    for architecture, result in best_results.items():

        print(
            f"{architecture}: "
            f"{result['objective']:.6f}"
        )

    print("\nResults saved to:", run_folder)

    print("Holdout dataset was not loaded.")
