
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    log_loss
)

from src.ml.models_v5 import TCNV5, GRUV5

from src.research.walk_forward_v5 import (
    load_development,
    create_folds,
    prepare_fold
)


# 1. Training configuration

@dataclass
class TrainConfig:

    learning_rate: float = 0.001
    weight_decay: float = 0.0001

    batch_size: int = 128
    max_epochs: int = 15

    patience: int = 5
    min_delta: float = 0.0001

    regression_weight: float = 1.0
    classification_weight: float = 1.0

    gradient_clip: float = 1.0


# 2. Reproducibility

def seed_everything(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.benchmark = False


# 3. Convert NumPy arrays to tensors

def prepare_tensors(data, device):

    X = torch.from_numpy(
        data["X"]
    ).to(device)

    # Convert decimal returns to percentage points

    y_return = torch.from_numpy(
        data["y_return"]
    ).to(device) * 100.0

    y_class = torch.from_numpy(
        data["y_class"]
    ).to(device)

    return X, y_return, y_class


# 4. Multi-task loss

def calculate_loss(
    predicted_returns,
    logits,
    y_return,
    y_class,
    regression_weight=1.0,
    classification_weight=1.0
):

    regression_loss = F.smooth_l1_loss(
        predicted_returns,
        y_return,
        beta=1.0
    )

    classification_loss = (
        F.binary_cross_entropy_with_logits(
            logits,
            y_class
        )
    )

    total_loss = (
        regression_weight * regression_loss
        + classification_weight * classification_loss
    )

    return (
        total_loss,
        regression_loss,
        classification_loss
    )


# 5. Train one epoch

def train_one_epoch(
    model,
    tensors,
    optimizer,
    config
):

    model.train()

    X, y_return, y_class = tensors

    n_samples = len(X)

    indices = torch.randperm(
        n_samples,
        device=X.device
    )

    total_loss = torch.zeros(
        (),
        device=X.device
    )

    for start in range(
        0, n_samples, config.batch_size
    ):

        batch = indices[
            start:start + config.batch_size
        ]

        optimizer.zero_grad(set_to_none=True)

        predicted_returns, logits = model(
            X[batch]
        )

        loss, _, _ = calculate_loss(
            predicted_returns,
            logits,
            y_return[batch],
            y_class[batch],
            config.regression_weight,
            config.classification_weight
        )

        if not torch.isfinite(loss):

            raise FloatingPointError(
                "Non-finite training loss"
            )

        # Backpropagation

        loss.backward()

        # Gradient clipping

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=config.gradient_clip,
            error_if_nonfinite=True
        )

        # Update neural network parameters

        optimizer.step()

        total_loss += loss.detach() * len(batch)

    return (total_loss / n_samples).item()


# 6. Early stopping evaluation

@torch.inference_mode()
def evaluate_loss(model, tensors, batch_size):

    model.eval()

    X, y_return, y_class = tensors

    totals = torch.zeros(
        3,
        device=X.device
    )

    for start in range(0, len(X), batch_size):

        end = min(start + batch_size, len(X))

        predicted_returns, logits = model(
            X[start:end]
        )

        losses = calculate_loss(
            predicted_returns,
            logits,
            y_return[start:end],
            y_class[start:end]
        )

        totals += torch.stack(losses) * (end - start)

    values = (totals / len(X)).cpu().tolist()

    return {
        "loss": values[0],
        "regression_loss": values[1],
        "classification_loss": values[2]
    }


# 7. Complete training procedure

def fit_model(
    model,
    prepared,
    config,
    device,
    verbose=True
):

    model = model.to(device)

    train_tensors = prepare_tensors(
        prepared["train"],
        device
    )

    early_tensors = prepare_tensors(
        prepared["early_stop"],
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2,
            min_lr=1e-6
        )
    )

    best_loss = float("inf")

    best_epoch = 0
    best_state = None

    epochs_without_improvement = 0

    history = []

    for epoch in range(
        1, config.max_epochs + 1
    ):

        train_loss = train_one_epoch(
            model,
            train_tensors,
            optimizer,
            config
        )

        early_metrics = evaluate_loss(
            model,
            early_tensors,
            config.batch_size
        )

        early_loss = early_metrics["loss"]

        if not np.isfinite(early_loss):

            raise FloatingPointError(
                "Non-finite early stopping loss"
            )

        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "early_loss": early_loss,
            "regression_loss": early_metrics[
                "regression_loss"
            ],
            "classification_loss": early_metrics[
                "classification_loss"
            ],
            "learning_rate": current_lr
        })

        if verbose:

            print(
                f"Epoch {epoch:02d}/{config.max_epochs} | "
                f"Train: {train_loss:.6f} | "
                f"Early: {early_loss:.6f} | "
                f"LR: {current_lr:.2e}"
            )

        # Save the best model in memory

        if early_loss < best_loss - config.min_delta:

            best_loss = early_loss

            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value
                in model.state_dict().items()
            }

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        # Reduce learning rate when learning stagnates

        scheduler.step(early_loss)

        # Early stopping

        if epochs_without_improvement >= config.patience:

            if verbose:

                print(f"Early stopping at epoch {epoch}")

            break

    assert best_state is not None

    # Restore best weights, not the final epoch weights

    model.load_state_dict(best_state)

    model.eval()

    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "best_loss": best_loss
    }


# 8. Inference

@torch.inference_mode()
def predict(model, X, device, batch_size=256):

    model.eval()

    all_returns = []
    all_probabilities = []

    for start in range(0, len(X), batch_size):

        batch = torch.from_numpy(
            X[start:start + batch_size]
        ).to(device)

        predicted_returns, logits = model(batch)

        # Convert back to decimal returns

        predicted_returns = (
            predicted_returns / 100.0
        )

        probabilities = torch.sigmoid(logits)

        all_returns.append(
            predicted_returns.cpu().numpy()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

    returns = np.concatenate(all_returns)

    probabilities = np.concatenate(
        all_probabilities
    )

    assert np.isfinite(returns).all()
    assert np.isfinite(probabilities).all()

    return returns, probabilities


# 9. Evaluation metrics

def compute_metrics(
    y_return,
    y_class,
    predicted_returns,
    probabilities
):

    metrics = {}

    for i, horizon in enumerate([15, 30, 60]):

        actual_return = y_return[:, i]

        estimated_return = predicted_returns[:, i]

        actual_class = y_class[:, i]

        probability = probabilities[:, i].astype(
            np.float64
        )

        # Regression errors in percentage points

        error = (
            estimated_return - actual_return
        ) * 100.0

        mae = np.abs(error).mean()

        rmse = np.sqrt(
            np.square(error).mean()
        )

        # Classification metrics

        if len(np.unique(actual_class)) == 2:

            ap = average_precision_score(
                actual_class,
                probability
            )

            auc = roc_auc_score(
                actual_class,
                probability
            )

        else:

            ap = float("nan")
            auc = float("nan")

        brier = np.square(
            probability - actual_class
        ).mean()

        cross_entropy = log_loss(
            actual_class,
            np.clip(probability, 1e-7, 1 - 1e-7),
            labels=[0, 1]
        )

        metrics[horizon] = {
            "mae_pp": float(mae),
            "rmse_pp": float(rmse),
            "average_precision": float(ap),
            "roc_auc": float(auc),
            "brier_score": float(brier),
            "log_loss": float(cross_entropy),
            "positive_ratio": float(actual_class.mean())
        }

    return metrics


# 10. Simple statistical baseline

def evaluate_baseline(train, evaluation):

    # Constant mean return estimated from training data

    mean_returns = train["y_return"].mean(axis=0)

    # Constant profitability probability

    class_prior = train["y_class"].mean(axis=0)

    predicted_returns = np.broadcast_to(
        mean_returns,
        evaluation["y_return"].shape
    )

    probabilities = np.broadcast_to(
        class_prior,
        evaluation["y_class"].shape
    )

    return compute_metrics(
        evaluation["y_return"],
        evaluation["y_class"],
        predicted_returns,
        probabilities
    )


# 11. Display evaluation report

def display_metrics(metrics, baseline):

    for horizon in [15, 30, 60]:

        print(f"\n--- Horizon {horizon}m ---")

        for name, value in metrics[horizon].items():

            reference = baseline[horizon][name]

            print(
                f"{name:20s}: "
                f"{value:.6f} | "
                f"Baseline: {reference:.6f}"
            )


# 12. Smoke training on fold 1

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    data = load_development()

    folds = create_folds(data)

    prepared = prepare_fold(
        data,
        folds[0],
        window_size=24
    )

    print("Train X:", prepared["train"]["X"].shape)

    print(
        "Early stopping X:",
        prepared["early_stop"]["X"].shape
    )

    print(
        "Training positive ratios:",
        prepared["train"]["y_class"].mean(axis=0)
    )

    config = TrainConfig()

    baseline = evaluate_baseline(
        prepared["train"],
        prepared["early_stop"]
    )

    architectures = {
        "TCN": TCNV5,
        "GRU": GRUV5
    }

    for name, architecture in architectures.items():

        seed_everything(42)

        print(f"\n========== {name} V5 TRAINING ==========")

        model = architecture()

        result = fit_model(
            model,
            prepared,
            config,
            device
        )

        early = prepared["early_stop"]

        predicted_returns, probabilities = predict(
            result["model"],
            early["X"],
            device
        )

        metrics = compute_metrics(
            early["y_return"],
            early["y_class"],
            predicted_returns,
            probabilities
        )

        print("\nBest epoch:", result["best_epoch"])

        print("Best loss:", result["best_loss"])

        print("\n========== EARLY STOPPING METRICS ==========")

        display_metrics(metrics, baseline)

    if device.type == "cuda":

        torch.cuda.synchronize()

        print(
            "\nPeak GPU allocated memory:",
            round(
                torch.cuda.max_memory_allocated()
                / 1024**2,
                2
            ),
            "MB"
        )

    print("\nTraining engine tests completed.")

    print("Outer validation not used for scoring.")
    print("Holdout dataset was not loaded.")
