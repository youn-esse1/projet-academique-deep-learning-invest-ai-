
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from src.ml.models_v5 import TCNV5, GRUV5

from src.research.train_engine_v5 import predict

from src.research.walk_forward_v5 import (
    load_development,
    create_folds,
    select_samples,
    get_window_indices,
    build_arrays
)

from optimize_strategy_v5 import (
    HORIZONS,
    FIXED,
    load_predictions,
    load_execution_paths,
    prepare_fold_arrays,
    simulate,
    financial_score
)

from optimize_ranking_strategy_v5 import (
    choose_strategy,
    evaluate_walk_forward
)


OUTPUT = Path(
    "results/experiments/v5/expanded_decisions"
)

ARCHITECTURES = {
    "TCN": TCNV5,
    "GRU": GRUV5
}


# 1. Recover original tuning experiment

def recover_tuning_run(source):

    calibration = json.loads(
        (source / "calibration_config.json").read_text()
    )

    ensemble_source = Path(
        calibration["source_ensemble_run"]
    )

    ensemble = json.loads(
        (ensemble_source / "ensemble_summary.json").read_text()
    )

    return Path(ensemble["source_tuning_run"])


# 2. Load saved models and their original scalers

def predict_fold(
    data,
    sample_ids,
    root,
    best,
    fold_id,
    device
):

    name = best["architecture"]

    checkpoint_path = (
        root
        / name.lower()
        / f"trial_{best['trial_number']:04d}"
        / f"fold_{fold_id}"
        / "model.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["architecture"] == name

    assert checkpoint["return_output_scale"] == 100.0

    assert checkpoint["feature_names"] == (
        data["feature_names"].tolist()
    )

    window = checkpoint["window_size"]

    assert window == best["parameters"]["window_size"]

    scaler = {
        "mean": checkpoint["scaler_mean"].numpy(),
        "std": checkpoint["scaler_std"].numpy()
    }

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

    return returns, probabilities


# 3. Verify predictions against the original OOF results

def verify_common_predictions(new, old, data):

    common_mask = (
        data["available_history"][
            new["sample_id"].to_numpy(dtype=int)
        ] >= 32
    )

    common = new.loc[common_mask].sort_values("sample_id")

    old = old.sort_values("sample_id")

    np.testing.assert_array_equal(
        common["sample_id"].to_numpy(),
        old["sample_id"].to_numpy()
    )

    np.testing.assert_array_equal(
        common["signal_time"].to_numpy(),
        old["signal_time"].to_numpy()
    )

    for horizon in HORIZONS:

        for name in ["tcn", "gru", "equal"]:

            np.testing.assert_allclose(
                common[f"{name}_return_{horizon}m"],
                old[f"{name}_return_{horizon}m"],
                rtol=1e-4,
                atol=1e-7
            )

            np.testing.assert_allclose(
                common[f"{name}_probability_{horizon}m"],
                old[f"{name}_probability_{horizon}m"],
                rtol=1e-4,
                atol=1e-5
            )

    print(
        f"Original predictions verified: {len(common)}"
    )


# 4. Generate expanded OOF predictions

def expand_predictions(old, source, device):

    root = recover_tuning_run(source)

    best_models = {

        name: json.loads(
            (root / f"best_{name.lower()}.json").read_text()
        )

        for name in ARCHITECTURES
    }

    required_window = max(

        best["parameters"]["window_size"]

        for best in best_models.values()
    )

    print("Tuning source:", root)
    print("Required common window:", required_window)

    data = load_development()

    folds = create_folds(data)

    frames = []

    for fold in folds:

        fold_id = fold["fold_id"]

        sample_ids = select_samples(
            data,
            fold["val_sessions"],
            required_window
        )

        frame = pd.DataFrame({

            "sample_id": sample_ids,

            "signal_time": pd.to_datetime(
                data["signal_time"][sample_ids],
                utc=True
            ),

            "session": pd.to_datetime(
                data["session"][sample_ids]
            ),

            "fold_id": fold_id,

            "available_history":
                data["available_history"][sample_ids]
        })

        print(f"\n========== FOLD {fold_id} ==========")

        print("Expanded decisions:", len(frame))

        for name, best in best_models.items():

            returns, probabilities = predict_fold(
                data,
                sample_ids,
                root,
                best,
                fold_id,
                device
            )

            for i, horizon in enumerate(HORIZONS):

                prefix = name.lower()

                frame[f"{prefix}_return_{horizon}m"] = (
                    returns[:, i]
                )

                frame[f"{prefix}_probability_{horizon}m"] = (
                    probabilities[:, i]
                )

        for i, horizon in enumerate(HORIZONS):

            frame[f"actual_return_{horizon}m"] = (
                data["y_return"][sample_ids, i]
            )

            frame[f"actual_class_{horizon}m"] = (
                data["y_class"][sample_ids, i]
            )

            frame[f"equal_return_{horizon}m"] = (

                frame[f"tcn_return_{horizon}m"]

                + frame[f"gru_return_{horizon}m"]

            ) / 2

            frame[f"equal_probability_{horizon}m"] = (

                frame[f"tcn_probability_{horizon}m"]

                + frame[f"gru_probability_{horizon}m"]

            ) / 2

            # Calibration was rejected

            frame[f"strategy_return_{horizon}m"] = (
                frame[f"equal_return_{horizon}m"]
            )

            frame[f"strategy_probability_{horizon}m"] = (
                frame[f"equal_probability_{horizon}m"]
            )

        verify_common_predictions(
            frame,
            old.loc[old["fold_id"] == fold_id],
            data
        )

        frames.append(frame)

    result = pd.concat(
        frames,
        ignore_index=True
    ).sort_values("signal_time")

    assert not result["sample_id"].duplicated().any()

    assert not result["signal_time"].duplicated().any()

    assert (
        result["session"] < pd.Timestamp("2026-08-07")
    ).all()

    return result.reset_index(drop=True)


# 5. Compare original and additional decisions

def signal_diagnostics(df):

    records = []

    universes = {

        "original_W32": df.loc[
            df["available_history"] >= 32
        ],

        "additional_decisions": df.loc[
            df["available_history"] < 32
        ],

        "expanded_W16": df
    }

    for name, current in universes.items():

        if current.empty:
            continue

        for horizon in HORIZONS:

            returns = current[
                f"strategy_return_{horizon}m"
            ]

            probabilities = current[
                f"strategy_probability_{horizon}m"
            ]

            actual = current[
                f"actual_return_{horizon}m"
            ]

            records.append({

                "universe": name,

                "horizon": horizon,

                "decisions": len(current),

                "positive_ev": int(
                    (returns > 0).sum()
                ),

                "max_predicted_return_pct":
                    returns.max() * 100,

                "probability_ic":
                    probabilities.corr(
                        actual,
                        method="spearman"
                    ),

                "regression_ic":
                    returns.corr(
                        actual,
                        method="spearman"
                    )
            })

    return pd.DataFrame(records)


# 6. Main

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    old, source = load_predictions()

    expanded = expand_predictions(
        old,
        source,
        device
    )

    print("\n========== EXPANDED COVERAGE ==========")

    print("Original decisions:", len(old))

    print("Expanded decisions:", len(expanded))

    print(
        "Additional decisions:",
        len(expanded) - len(old)
    )

    diagnostics = signal_diagnostics(expanded)

    print("\n========== EXPANDED SIGNAL DIAGNOSTICS ==========")

    print(
        diagnostics.round(6).to_string(index=False)
    )

    # Reuse the existing execution assumptions

    paths = load_execution_paths(expanded)

    arrays = {

        fold: prepare_fold_arrays(
            paths.loc[paths["fold_id"] == fold]
        )

        for fold in [1, 2, 3, 4]
    }

    # Original probability + positive return strategy

    fixed_report = pd.DataFrame([

        {
            "fold_id": fold,
            **simulate(arrays[fold], FIXED)
        }

        for fold in [2, 3, 4]
    ])

    print("\n========== FIXED STRATEGY ==========")

    print(fixed_report.to_string(index=False))

    # Original ranking optimization procedure
    # No additional search parameters

    report, ranking_diagnostics, searches = (
        evaluate_walk_forward(arrays)
    )

    print("\n========== EXPANDED RANKING SUMMARY ==========")

    print(report.to_string(index=False))

    pnl = float(report["net_pnl"].sum())

    best_trade = max(
        0.0,
        float(report["best_trade_pnl"].max())
    )

    profitable_folds = int(
        (report["net_pnl"] > 0).sum()
    )

    score = financial_score(
        report.to_dict("records")
    )

    print("\nFinancial score:", score)

    print("Total trades:", report["trades"].sum())

    print("Total P&L:", f"${pnl:,.2f}")

    print(
        "P&L without best trade:",
        f"${pnl - best_trade:,.2f}"
    )

    print("Profitable folds:", profitable_folds, "/ 3")

    candidate, candidates = choose_strategy(
        arrays,
        [1, 2, 3, 4]
    )

    # Conservative research acceptance rule

    passed = bool(

        candidate is not None

        and profitable_folds >= 2

        and score > 0

        and pnl - best_trade > 0
    )

    print("\n========== FINAL CANDIDATE ==========")

    print(
        json.dumps(candidate, indent=4)
        if candidate is not None
        else "CASH"
    )

    print(
        "Research acceptance:",
        "PASSED" if passed else "FAILED"
    )

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    folder = OUTPUT / run_id

    folder.mkdir(parents=True, exist_ok=False)

    expanded.to_csv(
        folder / "expanded_oof_predictions.csv",
        index=False
    )

    diagnostics.to_csv(
        folder / "signal_diagnostics.csv",
        index=False
    )

    fixed_report.to_csv(
        folder / "fixed_report.csv",
        index=False
    )

    report.to_csv(
        folder / "ranking_report.csv",
        index=False
    )

    ranking_diagnostics.to_csv(
        folder / "ranking_diagnostics.csv",
        index=False
    )

    searches.to_csv(
        folder / "historical_searches.csv",
        index=False
    )

    pd.DataFrame(candidates).to_csv(
        folder / "final_candidates.csv",
        index=False
    )

    with (folder / "summary.json").open("x") as f:

        json.dump({

            "source_calibration": str(source),

            "research_acceptance": passed,

            "candidate": candidate,

            "financial_score": score,

            "total_net_pnl": pnl,

            "pnl_without_best_trade": pnl - best_trade

        }, f, indent=4)

    print("\nResults saved to:", folder)
    print("No model was retrained.")
    print("Holdout NPZ was not loaded.")
    print("Official portfolio was not modified.")
