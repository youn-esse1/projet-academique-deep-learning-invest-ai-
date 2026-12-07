
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.research.walk_forward_v5 import (
    load_development,
    create_folds
)

from optimize_strategy_v5 import (
    load_predictions,
    FEE,
    SLIPPAGE,
    HORIZONS
)


LABELS = Path("data/processed/intel_profit_labels_v5.csv")

FEATURES = Path("data/processed/intel_features_v5.csv")

OUTPUT = Path("results/experiments/v5/signal_audit")


# 1. Recover optimized window sizes

def get_windows(calibration_source):

    with (calibration_source / "calibration_config.json").open() as f:
        calibration = json.load(f)

    ensemble_source = Path(
        calibration["source_ensemble_run"]
    )

    with (ensemble_source / "ensemble_summary.json").open() as f:
        ensemble = json.load(f)

    tuning_source = Path(
        ensemble["source_tuning_run"]
    )

    windows = {}

    for name in ["tcn", "gru"]:

        with (tuning_source / f"best_{name}.json").open() as f:
            best = json.load(f)

        windows[name] = best["parameters"]["window_size"]

    return windows


# 2. Load development validation labels only

def load_labels(folds):

    session_map = {

        pd.Timestamp(session).strftime("%Y-%m-%d"): fold["fold_id"]

        for fold in folds

        for session in fold["val_sessions"]
    }

    columns = [
        "session",
        "signal_time",
        "horizon_min",
        "available_history",
        "entry_price",
        "exit_price",
        "buy_fill",
        "sell_fill",
        "net_return"
    ]

    frames = []

    for chunk in pd.read_csv(
        LABELS,
        usecols=columns,
        chunksize=20000
    ):

        chunk["session"] = pd.to_datetime(
            chunk["session"]
        ).dt.strftime("%Y-%m-%d")

        chunk = chunk.loc[
            chunk["session"].isin(session_map)
            & (chunk["available_history"] >= 12)
        ].copy()

        chunk["fold_id"] = chunk["session"].map(
            session_map
        )

        frames.append(chunk)

    df = pd.concat(frames, ignore_index=True)

    df["signal_time"] = pd.to_datetime(
        df["signal_time"],
        utc=True
    )

    assert not df.duplicated(
        ["signal_time", "horizon_min"]
    ).any()

    assert (
        df["session"] < "2026-08-07"
    ).all()

    assert (
        df.groupby("signal_time").size() == 3
    ).all()

    return df


# 3. Audit transaction costs

def audit_costs(df):

    df = df.copy()

    np.testing.assert_allclose(
        df["buy_fill"],
        df["entry_price"] * (1 + SLIPPAGE)
    )

    np.testing.assert_allclose(
        df["sell_fill"],
        df["exit_price"] * (1 - SLIPPAGE)
    )

    df["gross_return"] = (
        df["exit_price"] / df["entry_price"] - 1
    )

    for scale in [0.0, 0.5, 1.0]:

        fee = FEE * scale
        slippage = SLIPPAGE * scale

        entry_cost = (
            df["entry_price"]
            * (1 + slippage)
            * (1 + fee)
        )

        exit_proceeds = (
            df["exit_price"]
            * (1 - slippage)
            * (1 - fee)
        )

        df[f"return_cost_{scale}"] = (
            exit_proceeds / entry_cost - 1
        )

    np.testing.assert_allclose(
        df["return_cost_1.0"],
        df["net_return"],
        rtol=1e-6,
        atol=1e-8
    )

    print("\nCost consistency: PASSED")

    return df


# 4. Summarize potential opportunities

def summarize_universe(df, name):

    records = []

    for horizon in HORIZONS:

        current = df.loc[
            df["horizon_min"] == horizon
        ]

        records.append({

            "universe": name,

            "horizon": horizon,

            "opportunities": len(current),

            "mean_gross_pct":
                current["gross_return"].mean() * 100,

            "mean_half_cost_pct":
                current["return_cost_0.5"].mean() * 100,

            "mean_net_pct":
                current["net_return"].mean() * 100,

            "gross_positive_pct":
                (current["gross_return"] > 0).mean() * 100,

            "net_positive_pct":
                (current["net_return"] > 0).mean() * 100,

            "net_p95_pct":
                current["net_return"].quantile(0.95) * 100
        })

    return records


# 5. Load causal features at decision time

def load_features(labels, feature_names):

    wanted = pd.DatetimeIndex(
        labels["signal_time"].unique()
    )

    frames = []

    for chunk in pd.read_csv(
        FEATURES,
        usecols=["bar_end", *feature_names],
        chunksize=20000
    ):

        chunk["bar_end"] = pd.to_datetime(
            chunk["bar_end"],
            utc=True
        )

        chunk = chunk.loc[
            chunk["bar_end"].isin(wanted)
        ].copy()

        frames.append(chunk)

    features = pd.concat(
        frames,
        ignore_index=True
    )

    features = features.rename(
        columns={"bar_end": "signal_time"}
    )

    assert not features["signal_time"].duplicated().any()

    assert len(features) == len(wanted)

    result = labels.merge(
        features,
        on="signal_time",
        how="left",
        validate="many_to_one"
    )

    assert np.isfinite(
        result[feature_names].to_numpy()
    ).all()

    return result


# 6. Rank correlation: feature versus future return

def rank_correlation(x, y):

    if x.nunique() < 2 or y.nunique() < 2:
        return np.nan

    return float(
        x.corr(y, method="spearman")
    )


def audit_features(df, feature_names):

    records = []

    for horizon in HORIZONS:

        for feature in feature_names:

            scores = []

            for fold in [1, 2, 3, 4]:

                current = df.loc[
                    (df["horizon_min"] == horizon)
                    & (df["fold_id"] == fold)
                ]

                ic = rank_correlation(
                    current[feature],
                    current["net_return"]
                )

                scores.append(ic)

            valid = np.asarray(scores)
            valid = valid[np.isfinite(valid)]

            if len(valid) == 0:
                continue

            consistent = max(
                int((valid > 0).sum()),
                int((valid < 0).sum())
            )

            records.append({

                "horizon": horizon,
                "feature": feature,

                "fold_1_ic": scores[0],
                "fold_2_ic": scores[1],
                "fold_3_ic": scores[2],
                "fold_4_ic": scores[3],

                "mean_ic": float(valid.mean()),
                "std_ic": float(valid.std()),

                "consistent_folds": consistent,
                "valid_folds": len(valid)
            })

    result = pd.DataFrame(records)

    result["abs_mean_ic"] = (
        result["mean_ic"].abs()
    )

    return result.sort_values(
        ["horizon", "abs_mean_ic"],
        ascending=[True, False]
    )


# 7. Audit model predictions directly

def audit_model_signal(common, predictions):

    merged = common.merge(
        predictions,
        on="signal_time",
        how="left",
        validate="many_to_one",
        suffixes=("", "_oof")
    )

    records = []

    for horizon in HORIZONS:

        for fold in [1, 2, 3, 4]:

            current = merged.loc[
                (merged["horizon_min"] == horizon)
                & (merged["fold_id"] == fold)
            ]

            actual = current["net_return"]

            probability = current[
                f"strategy_probability_{horizon}m"
            ]

            estimated_return = current[
                f"strategy_return_{horizon}m"
            ]

            assert probability.notna().all()
            assert estimated_return.notna().all()

            records.append({

                "horizon": horizon,
                "fold": fold,

                "probability_ic": rank_correlation(
                    probability,
                    actual
                ),

                "regression_ic": rank_correlation(
                    estimated_return,
                    actual
                )
            })

    return pd.DataFrame(records)


# 8. Main

if __name__ == "__main__":

    predictions, source = load_predictions()

    windows = get_windows(source)

    required_window = max(windows.values())

    print("\n========== OPTIMIZED WINDOWS ==========")

    print("TCN:", windows["tcn"])
    print("GRU:", windows["gru"])
    print("Required common window:", required_window)

    data = load_development()

    feature_names = data["feature_names"].tolist()

    folds = create_folds(data)

    labels = audit_costs(
        load_labels(folds)
    )

    common = labels.loc[
        labels["available_history"] >= 32
    ].copy()

    # Verify exact correspondence with previous OOF samples

    assert len(common) == len(predictions) * 3

    assert set(common["signal_time"]) == set(
        predictions["signal_time"]
    )

    expanded = labels.loc[
        labels["available_history"] >= required_window
    ].copy()

    universes = {
        "common_W32": common,
        "optimized_pair": expanded,
        "all_W12": labels
    }

    print("\n========== DECISION COVERAGE ==========")

    for name, frame in universes.items():

        print(
            name,
            "| Decisions:",
            frame["signal_time"].nunique()
        )

        print(
            frame.groupby("fold_id")[
                "signal_time"
            ].nunique().to_dict()
        )

    cost_report = []

    for name, frame in universes.items():

        cost_report.extend(
            summarize_universe(frame, name)
        )

    cost_report = pd.DataFrame(cost_report)

    print("\n========== COST SENSITIVITY ==========")

    print(
        cost_report.round(4).to_string(index=False)
    )

    features = load_features(
        common,
        feature_names
    )

    feature_report = audit_features(
        features,
        feature_names
    )

    print("\n========== TOP FEATURE SIGNALS ==========")

    print(
        feature_report.groupby("horizon")
        .head(5)
        .round(5)
        .to_string(index=False)
    )

    model_report = audit_model_signal(
        common,
        predictions
    )

    print("\n========== MODEL RETURN CORRELATIONS ==========")

    print(
        model_report.round(5).to_string(index=False)
    )

    print("\nMean correlations by horizon:")

    print(
        model_report.groupby("horizon")[
            ["probability_ic", "regression_ic"]
        ].mean().round(5).to_string()
    )

    # Preserve experiment outputs

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    folder = OUTPUT / run_id

    folder.mkdir(parents=True, exist_ok=False)

    cost_report.to_csv(
        folder / "cost_sensitivity.csv",
        index=False
    )

    feature_report.to_csv(
        folder / "feature_signal_audit.csv",
        index=False
    )

    model_report.to_csv(
        folder / "model_signal_audit.csv",
        index=False
    )

    print("\nResults saved to:", folder)

    print("Holdout NPZ was not loaded.")
    print("No model was retrained.")
    print("Official portfolio was not modified.")
