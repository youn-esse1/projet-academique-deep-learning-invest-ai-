
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ml.models_v5 import TCNV5, GRUV5

from src.research.train_engine_v5 import (
    seed_everything,
    prepare_tensors,
    compute_metrics,
    evaluate_baseline
)

from src.research.walk_forward_v5 import (
    load_development,
    create_folds,
    prepare_fold,
    WINDOW_SIZES
)

from src.research.optimize_models_v5 import (
    calculate_score,
    aggregate_scores
)

from evaluate_ensemble_v5 import load_best_trial

from optimize_strategy_v5 import (
    Policy,
    HORIZONS,
    load_predictions,
    load_execution_paths,
    prepare_fold_arrays,
    simulate,
    financial_score
)


# 1. Configuration

OUTPUT = Path("results/experiments/v5/expected_value")

MAX_EPOCHS = 20
PATIENCE = 5
BATCH_SIZE = 128

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.001

ARCHITECTURES = {
    "TCN": TCNV5,
    "GRU": GRUV5
}

POLICY = Policy("dynamic", 0.0, 0.0)


# 2. Expected Value Model

class ExpectedValueModel(nn.Module):

    def __init__(self, architecture, params):

        super().__init__()

        self.backbone = ARCHITECTURES[architecture](
            **params
        )

        # Replace the original prediction heads
        if hasattr(self.backbone, "heads"):
            self.backbone.heads = nn.Identity()

        hidden_size = params["hidden_size"]

        self.dropout = nn.Dropout(params["dropout"])

        self.probability_head = nn.Linear(hidden_size, 3)

        self.gain_head = nn.Linear(hidden_size, 3)

        self.loss_head = nn.Linear(hidden_size, 3)

    def forward(self, x):

        sequence = self.backbone.encode(x)

        representation = self.dropout(
            sequence[:, -1, :]
        )

        logits = self.probability_head(
            representation
        )

        # Positive magnitudes, in percentage points

        gain = F.softplus(
            self.gain_head(representation)
        )

        loss = F.softplus(
            self.loss_head(representation)
        )

        return logits, gain, loss


# 3. Conditional loss functions

def masked_mse(prediction, target, mask):

    mask = mask.to(prediction.dtype)

    squared_error = (
        prediction - target
    ).square()

    numerator = (
        squared_error * mask
    ).sum(dim=0)

    denominator = mask.sum(dim=0)

    valid = denominator > 0

    per_horizon = (
        numerator / denominator.clamp_min(1)
    )

    return (
        (per_horizon * valid).sum()
        / valid.sum().clamp_min(1)
    )


def calculate_loss(model, X, y_return, y_class):

    logits, gain, loss = model(X)

    profitable = y_class == 1

    unprofitable = ~profitable

    gain_targets = y_return.clamp_min(0)

    loss_targets = (-y_return).clamp_min(0)

    classification_loss = (
        F.binary_cross_entropy_with_logits(
            logits,
            y_class
        )
    )

    gain_loss = masked_mse(
        gain,
        gain_targets,
        profitable
    )

    downside_loss = masked_mse(
        loss,
        loss_targets,
        unprofitable
    )

    total = (
        classification_loss
        + 0.5 * gain_loss
        + 0.5 * downside_loss
    )

    return total


# 4. Train model

def fit_model(model, prepared, device):

    model = model.to(device)

    X, y_return, y_class = prepare_tensors(
        prepared["train"],
        device
    )

    early = prepare_tensors(
        prepared["early_stop"],
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2
        )
    )

    best_state = None
    best_loss = float("inf")
    best_epoch = 0
    patience = 0

    history = []

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        indices = torch.randperm(
            len(X),
            device=device
        )

        total = 0.0

        for batch in indices.split(BATCH_SIZE):

            optimizer.zero_grad(set_to_none=True)

            loss = calculate_loss(
                model,
                X[batch],
                y_return[batch],
                y_class[batch]
            )

            if not torch.isfinite(loss):
                raise FloatingPointError("Invalid loss")

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
                error_if_nonfinite=True
            )

            optimizer.step()

            total += loss.item() * len(batch)

        model.eval()

        with torch.inference_mode():

            early_loss = calculate_loss(
                model,
                *early
            ).item()

        if not np.isfinite(early_loss):
            raise FloatingPointError("Invalid early loss")

        history.append({
            "epoch": epoch,
            "train_loss": total / len(X),
            "early_loss": early_loss
        })

        if early_loss < best_loss - 0.0001:

            best_loss = early_loss
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value
                in model.state_dict().items()
            }

            patience = 0

        else:

            patience += 1

        scheduler.step(early_loss)

        if patience >= PATIENCE:
            break

    assert best_state is not None

    model.load_state_dict(best_state)

    model.eval()

    print(
        f"Best epoch: {best_epoch} | "
        f"Early loss: {best_loss:.6f}"
    )

    return model, best_epoch, history


# 5. Generate expected value predictions

@torch.inference_mode()
def predict(model, X, device):

    model.eval()

    outputs = []

    for start in range(0, len(X), BATCH_SIZE):

        batch = torch.from_numpy(
            X[start:start + BATCH_SIZE]
        ).to(device)

        logits, gain, loss = model(batch)

        probability = torch.sigmoid(logits)

        # Convert magnitudes to decimal returns

        gain = gain / 100.0
        loss = loss / 100.0

        expected_value = (
            probability * gain
            - (1 - probability) * loss
        )

        components = torch.stack([
            probability,
            gain,
            loss,
            expected_value
        ], dim=-1)

        outputs.append(
            components.cpu().numpy()
        )

    result = np.concatenate(outputs)

    assert np.isfinite(result).all()

    # Shape: (samples, horizons, components)

    assert result.shape == (len(X), 3, 4)

    return result


# 6. Recover the exact previous tuning run

def recover_tuning_run(calibration_source):

    with (
        calibration_source / "calibration_config.json"
    ).open() as file:

        calibration = json.load(file)

    ensemble_source = Path(
        calibration["source_ensemble_run"]
    )

    with (
        ensemble_source / "ensemble_summary.json"
    ).open() as file:

        ensemble = json.load(file)

    return Path(ensemble["source_tuning_run"])


# 7. Extract architecture hyperparameters

def get_model_params(best):

    params = best["parameters"]

    result = {

        "input_size": 19,

        "hidden_size": params["hidden_size"],

        "num_layers": params["num_layers"],

        "dropout": params["dropout"]
    }

    if best["architecture"] == "TCN":

        result["kernel_size"] = params["kernel_size"]

    return result


# 8. Main experiment

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    old_predictions, calibration_source = (
        load_predictions()
    )

    market_paths = load_execution_paths(
        old_predictions
    )

    tuning_root = recover_tuning_run(
        calibration_source
    )

    best_models = {

        name: load_best_trial(tuning_root, name)

        for name in ARCHITECTURES
    }

    data = load_development()

    folds = create_folds(data)

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    folder = OUTPUT / run_id

    folder.mkdir(parents=True, exist_ok=False)

    reports = []
    prediction_frames = []

    for fold in folds:

        fold_id = fold["fold_id"]

        print(f"\n========== FOLD {fold_id} ==========")

        frame = market_paths.loc[
            market_paths["fold_id"] == fold_id
        ].sort_values("signal_time")

        arrays = prepare_fold_arrays(frame)

        predictions = {}

        output = frame[
            ["sample_id", "signal_time", "session", "fold_id"]
        ].copy()

        reference = prepare_fold(
            data,
            fold,
            min(WINDOW_SIZES)
        )

        validation = reference["validation"]

        baseline = evaluate_baseline(
            reference["train"],
            validation
        )

        for name, best in best_models.items():

            print(f"\nTraining {name}-EV")

            seed_everything(42 + fold_id)

            window = best["parameters"]["window_size"]

            params = get_model_params(best)

            prepared = prepare_fold(
                data,
                fold,
                window
            )

            current = prepared["validation"]

            np.testing.assert_array_equal(
                current["sample_ids"],
                frame["sample_id"].to_numpy()
            )

            np.testing.assert_array_equal(
                current["signal_time"],
                arrays["signals"]
            )

            model = ExpectedValueModel(
                name,
                params
            )

            model, epoch, history = fit_model(
                model,
                prepared,
                device
            )

            components = predict(
                model,
                current["X"],
                device
            )

            predictions[name] = components

            model_folder = (
                folder
                / name.lower()
                / f"fold_{fold_id}"
            )

            model_folder.mkdir(parents=True)

            torch.save({

                "architecture": name,
                "model_type": "expected_value",
                "model_params": params,
                "window_size": window,
                "best_epoch": epoch,
                "feature_names": data["feature_names"].tolist(),

                "scaler_mean": torch.from_numpy(
                    prepared["scaler"]["mean"]
                ),

                "scaler_std": torch.from_numpy(
                    prepared["scaler"]["std"]
                ),

                "model_state_dict": {
                    k: v.detach().cpu()
                    for k, v in model.state_dict().items()
                }

            }, model_folder / "model.pt")

            pd.DataFrame(history).to_csv(
                model_folder / "history.csv",
                index=False
            )

            for i, horizon in enumerate(HORIZONS):

                prefix = name.lower()

                for j, component in enumerate([
                    "probability", "gain", "loss", "ev"
                ]):

                    output[
                        f"{prefix}_{component}_{horizon}m"
                    ] = components[:, i, j]

        # 50/50 ensemble of the expected values

        probabilities = (
            predictions["TCN"][:, :, 0]
            + predictions["GRU"][:, :, 0]
        ) / 2

        expected_returns = (
            predictions["TCN"][:, :, 3]
            + predictions["GRU"][:, :, 3]
        ) / 2

        for i, horizon in enumerate(HORIZONS):

            output[f"ev_return_{horizon}m"] = (
                expected_returns[:, i]
            )

            output[f"ev_probability_{horizon}m"] = (
                probabilities[:, i]
            )

            print(
                f"{horizon}m | "
                f"Positive EV: "
                f"{(expected_returns[:, i] > 0).sum()} | "
                f"Mean EV: "
                f"{expected_returns[:, i].mean():.4%} | "
                f"Max EV: "
                f"{expected_returns[:, i].max():.4%}"
            )

        # Predictive comparison

        metrics = compute_metrics(
            validation["y_return"],
            validation["y_class"],
            expected_returns,
            probabilities
        )

        score = calculate_score(metrics, baseline)

        # Financial research simulation

        ev_arrays = {
            **arrays,
            "returns": expected_returns,
            "probabilities": probabilities
        }

        result = simulate(ev_arrays, POLICY)

        reports.append({
            "fold_id": fold_id,
            "predictive_score": score,
            **result
        })

        prediction_frames.append(output)

        print("Trades:", result["trades"])

        print(
            "Net P&L:",
            f"${result['net_pnl']:,.2f}"
        )

        print(
            "Return:",
            f"{result['return_pct']:+.4f}%"
        )

    report = pd.DataFrame(reports)

    print("\n========== EXPECTED VALUE SUMMARY ==========")

    print(report.to_string(index=False))

    print(
        "\nPredictive objective:",
        aggregate_scores(
            report["predictive_score"].to_numpy()
        )
    )

    print(
        "Financial score:",
        financial_score(reports)
    )

    print("Total trades:", report["trades"].sum())

    print(
        "Total P&L across separate folds:",
        f"${report['net_pnl'].sum():,.2f}"
    )

    print(
        "Profitable folds:",
        int((report["net_pnl"] > 0).sum()),
        "/ 4"
    )

    total_pnl = report["net_pnl"].sum()

    best_trade = max(
        0.0,
        report["best_trade_pnl"].max()
    )

    print(
        "Total P&L without best trade:",
        f"${total_pnl - best_trade:,.2f}"
    )

    report.to_csv(
        folder / "fold_report.csv",
        index=False
    )

    pd.concat(
        prediction_frames,
        ignore_index=True
    ).to_csv(
        folder / "ev_oof_predictions.csv",
        index=False
    )

    with (folder / "experiment_config.json").open("x") as file:

        json.dump({
            "source_tuning": str(tuning_root),
            "source_calibration": str(calibration_source),
            "max_epochs": MAX_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "tcn_weight": 0.5,
            "gru_weight": 0.5,
            "minimum_expected_return": 0.0
        }, file, indent=4)

    print("\nResults saved to:", folder)
    print("Holdout NPZ was not loaded.")
    print("Official portfolio was not modified.")
