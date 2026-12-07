
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
import mlflow

from src.ml.models_v5 import TCNV5, GRUV5

from src.research.train_engine_v5 import (
    TrainConfig,
    seed_everything,
    fit_model
)

from src.research.walk_forward_v5 import (
    load_development,
    select_samples,
    get_window_indices,
    fit_scaler,
    build_arrays,
    verify_boundary
)


# 1. Configuration

SOURCE = Path(
    "results/experiments/v5/expanded_decisions/"
    "20261127T040337032825Z"
)

OUTPUT = Path(
    "results/experiments/v5/final_models"
)

HOLDOUT_START = np.datetime64("2026-08-07")

EARLY_STOP_SESSIONS = 30

ARCHITECTURES = {
    "TCN": TCNV5,
    "GRU": GRUV5
}


# 2. Recover previous experiments

def load_json(path):

    return json.loads(path.read_text())


def recover_configuration():

    expanded = load_json(
        SOURCE / "summary.json"
    )

    assert expanded["research_acceptance"] is False

    assert expanded["candidate"] is None

    calibration_source = Path(
        expanded["source_calibration"]
    )

    calibration = load_json(
        calibration_source / "calibration_config.json"
    )

    assert calibration["use_calibration"] is False

    assert calibration["tcn_weight"] == 0.5
    assert calibration["gru_weight"] == 0.5

    ensemble_source = Path(
        calibration["source_ensemble_run"]
    )

    ensemble = load_json(
        ensemble_source / "ensemble_summary.json"
    )

    tuning_source = Path(
        ensemble["source_tuning_run"]
    )

    best_models = {

        name: load_json(
            tuning_source / f"best_{name.lower()}.json"
        )

        for name in ARCHITECTURES
    }

    return tuning_source, best_models, calibration


# 3. Prepare final chronological split

def prepare_final_split(data):

    sessions = np.unique(data["session"])

    assert len(sessions) == 440

    assert np.all(sessions < HOLDOUT_START)

    train_sessions = sessions[:-EARLY_STOP_SESSIONS]

    early_sessions = sessions[-EARLY_STOP_SESSIONS:]

    assert len(train_sessions) == 410

    assert (
        train_sessions.max()
        < early_sessions.min()
    )

    print("\n========== FINAL SPLIT ==========")

    print("Training sessions:", len(train_sessions))

    print(
        "Training period:",
        train_sessions.min(),
        "->",
        train_sessions.max()
    )

    print("Early stopping sessions:", len(early_sessions))

    print(
        "Early stopping period:",
        early_sessions.min(),
        "->",
        early_sessions.max()
    )

    return train_sessions, early_sessions


# 4. Prepare data for each architecture

def prepare_model_data(
    data,
    train_sessions,
    early_sessions,
    window_size
):

    train_ids = select_samples(
        data,
        train_sessions,
        window_size
    )

    # Preserve the original Optuna early stopping protocol

    early_ids = select_samples(
        data,
        early_sessions,
        32
    )

    train_indices = get_window_indices(
        data,
        train_ids,
        window_size
    )

    early_indices = get_window_indices(
        data,
        early_ids,
        window_size
    )

    verify_boundary(
        data,
        train_ids,
        early_indices
    )

    assert (
        data["label_end"][early_ids].max()
        < HOLDOUT_START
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

    print("Training shape:", train["X"].shape)

    print(
        "Early stopping shape:",
        early_stop["X"].shape
    )

    return {
        "train": train,
        "early_stop": early_stop,
        "scaler": scaler
    }


# 5. Recover optimized hyperparameters

def get_configuration(best, client):

    parameters = best["parameters"]

    model_params = {
        "input_size": 19,
        "hidden_size": parameters["hidden_size"],
        "num_layers": parameters["num_layers"],
        "dropout": parameters["dropout"]
    }

    if best["architecture"] == "TCN":

        model_params["kernel_size"] = (
            parameters["kernel_size"]
        )

    ratio = parameters["loss_ratio"]

    # Recover the exact training budget from MLflow

    run = client.get_run(
        best["mlflow_run_id"]
    )

    max_epochs = int(
        run.data.params["max_epochs"]
    )

    config = TrainConfig(

        learning_rate=parameters["learning_rate"],

        weight_decay=parameters["weight_decay"],

        batch_size=parameters["batch_size"],

        max_epochs=max_epochs,

        patience=5,

        regression_weight=(
            2 * ratio / (1 + ratio)
        ),

        classification_weight=(
            2 / (1 + ratio)
        )
    )

    return model_params, config


# 6. Artifact integrity

def sha256(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


# 7. Main

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    tuning_source, best_models, calibration = (
        recover_configuration()
    )

    print("Tuning source:", tuning_source)

    mlflow.set_tracking_uri(
        f"sqlite:///{tuning_source / 'mlflow.db'}"
    )

    client = mlflow.MlflowClient()

    # Development dataset only

    data = load_development()

    train_sessions, early_sessions = (
        prepare_final_split(data)
    )

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    folder = (OUTPUT / run_id).resolve()

    folder.mkdir(parents=True, exist_ok=False)

    manifest = {
        "version": "V5",
        "ticker": "INTC",
        "source_tuning_run": str(tuning_source),
        "source_expanded_experiment": str(SOURCE.resolve()),
        "horizons": [15, 30, 60],
        "feature_names": data["feature_names"].tolist(),
        "ensemble_weights": {
            "TCN": 0.5,
            "GRU": 0.5
        },
        "calibrators": calibration["calibrators"],
        "strategy": "cash",
        "initial_capital": 1_000_000,
        "holdout_start": "2026-08-07",
        "training_sessions": len(train_sessions),
        "early_stop_sessions": len(early_sessions),
        "training_end": str(train_sessions.max()),
        "early_stop_end": str(early_sessions.max()),
        "models": {}
    }

    for name, best in best_models.items():

        print(f"\n========== FINAL {name} ==========")

        seed_everything(42)

        window = best["parameters"]["window_size"]

        prepared = prepare_model_data(
            data,
            train_sessions,
            early_sessions,
            window
        )

        model_params, config = get_configuration(
            best,
            client
        )

        model = ARCHITECTURES[name](
            **model_params
        )

        fitted = fit_model(
            model,
            prepared,
            config,
            device
        )

        checkpoint = {

            "architecture": name,

            "model_params": model_params,

            "window_size": window,

            "feature_names": (
                data["feature_names"].tolist()
            ),

            "horizons": [15, 30, 60],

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

                for key, value in
                fitted["model"].state_dict().items()
            }
        }

        checkpoint_path = (
            folder / f"{name.lower()}_final_v5.pt"
        )

        torch.save(
            checkpoint,
            checkpoint_path
        )

        pd.DataFrame(
            fitted["history"]
        ).to_csv(
            folder / f"{name.lower()}_history.csv",
            index=False
        )

        # Verify checkpoint can be loaded

        restored = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        restored_model = ARCHITECTURES[name](
            **restored["model_params"]
        )

        restored_model.load_state_dict(
            restored["model_state_dict"]
        )

        manifest["models"][name] = {

            "checkpoint": checkpoint_path.name,

            "sha256": sha256(checkpoint_path),

            "source_trial": best["trial_number"],

            "window_size": window,

            "model_params": model_params,

            "train_config": asdict(config),

            "best_epoch": fitted["best_epoch"],

            "best_early_loss": fitted["best_loss"]
        }

        print("\nBest epoch:", fitted["best_epoch"])

        print("Best loss:", fitted["best_loss"])

        print("Checkpoint verification: PASSED")

        del fitted, model

    # Minimum history for joint predictions

    manifest["required_window"] = max(

        model["window_size"]

        for model in manifest["models"].values()
    )

    # Freeze configuration before opening holdout

    manifest["holdout_protocol"] = {
        "primary_window": manifest["required_window"],
        "secondary_window": 32,
        "refit_after_holdout": False,
        "retune_after_holdout": False
    }

    with (folder / "manifest.json").open("x") as file:

        json.dump(manifest, file, indent=4)

    print("\n========== FINAL TRAINING SUMMARY ==========")

    for name, config in manifest["models"].items():

        print(
            f"{name} | "
            f"Window: {config['window_size']} | "
            f"Best epoch: {config['best_epoch']} | "
            f"Early loss: {config['best_early_loss']:.6f}"
        )

    print("Ensemble weights: TCN 50% / GRU 50%")

    print("Strategy:", manifest["strategy"])

    print("Required window:", manifest["required_window"])

    print("\nFinal models saved to:", folder)

    print("Model configuration frozen.")
    print("Holdout dataset was not loaded.")
    print("Official portfolio was not modified.")
