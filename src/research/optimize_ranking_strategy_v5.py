
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from optimize_strategy_v5 import (
    Policy,
    CASH,
    HORIZONS,
    load_predictions,
    load_execution_paths,
    prepare_fold_arrays,
    simulate,
    financial_score
)


# 1. Configuration

QUANTILES = [0.80, 0.90, 0.95, 0.975]

MIN_TRADES = 5

OUTPUT = Path(
    "results/experiments/v5/ranking_strategy"
)


# 2. Fit probability threshold on historical folds

def fit_threshold(arrays, fit_folds, horizon, quantile):

    index = HORIZONS.index(horizon)

    historical_scores = np.concatenate([

        arrays[fold]["probabilities"][:, index]

        for fold in fit_folds
    ])

    return float(
        np.quantile(historical_scores, quantile)
    )


# 3. Create a classification-only policy

def create_policy(horizon, threshold):

    return Policy(

        mode=str(horizon),

        probability_threshold=threshold,

        # Disable the regression filter
        minimum_return=-np.inf
    )


# 4. Select strategy using previous folds only

def choose_strategy(arrays, fit_folds):

    candidates = []

    for horizon in HORIZONS:

        for quantile in QUANTILES:

            threshold = fit_threshold(
                arrays,
                fit_folds,
                horizon,
                quantile
            )

            policy = create_policy(
                horizon,
                threshold
            )

            metrics = [

                simulate(arrays[fold], policy)

                for fold in fit_folds
            ]

            score = financial_score(metrics)

            total_pnl = sum(
                row["net_pnl"] for row in metrics
            )

            best_trade = max(
                0.0,
                max(
                    row["best_trade_pnl"]
                    for row in metrics
                )
            )

            pnl_without_best = total_pnl - best_trade

            enough_trades = all(

                row["trades"] >= MIN_TRADES

                for row in metrics
            )

            eligible = (

                enough_trades

                and score > 0

                and pnl_without_best > 0
            )

            candidates.append({

                "horizon": horizon,

                "quantile": quantile,

                "threshold": threshold,

                "score": score,

                "total_trades": sum(
                    row["trades"] for row in metrics
                ),

                "total_pnl": total_pnl,

                "pnl_without_best": pnl_without_best,

                "eligible": eligible
            })

    eligible = [
        row for row in candidates
        if row["eligible"]
    ]

    if not eligible:

        return None, candidates

    best = max(
        eligible,
        key=lambda row: row["score"]
    )

    return best, candidates


# 5. Verify whether high scores indicate better returns

def ranking_diagnostic(
    arrays,
    fit_folds,
    evaluation_fold
):

    current = arrays[evaluation_fold]

    reports = []

    print("\n========== RANKING DIAGNOSTIC ==========")

    for index, horizon in enumerate(HORIZONS):

        # Predefined diagnostic: historical top 10%

        threshold = fit_threshold(
            arrays,
            fit_folds,
            horizon,
            0.90
        )

        probabilities = current[
            "probabilities"
        ][:, index]

        # Realized net returns for hypothetical trades

        realized_returns = (

            current["exit_proceeds"][:, index]

            / current["entry_costs"][:, index]

            - 1
        )

        selected = probabilities >= threshold

        overall_mean = float(
            realized_returns.mean()
        )

        selected_returns = realized_returns[
            selected
        ]

        selected_mean = (

            float(selected_returns.mean())

            if len(selected_returns)

            else None
        )

        profitable_ratio = (

            float((selected_returns > 0).mean())

            if len(selected_returns)

            else None
        )

        report = {

            "fold_id": evaluation_fold,

            "horizon": horizon,

            "threshold": threshold,

            "selected_signals": int(selected.sum()),

            "total_signals": len(probabilities),

            "overall_mean_net_return": overall_mean,

            "selected_mean_net_return": selected_mean,

            "selected_profitable_ratio": profitable_ratio
        }

        reports.append(report)

        print(f"\nHorizon: {horizon}m")

        print(f"Historical threshold: {threshold:.4f}")

        print("Selected signals:", selected.sum())

        print(
            "Overall mean net return:",
            f"{overall_mean:.4%}"
        )

        if selected_mean is not None:

            print(
                "Selected mean net return:",
                f"{selected_mean:.4%}"
            )

            print(
                "Selected profitable ratio:",
                f"{profitable_ratio:.2%}"
            )

        else:

            print("No eligible signals.")

    return reports


# 6. Chronological strategy evaluation

def evaluate_walk_forward(arrays):

    reports = []
    diagnostics = []
    searches = []

    for fold in [2, 3, 4]:

        fit_folds = list(range(1, fold))

        # Check chronological order

        for previous in fit_folds:

            assert (

                arrays[previous]["exit_times"].max()

                < arrays[fold]["signals"].min()
            )

        # Select strategy before using evaluation outcomes

        best, candidates = choose_strategy(
            arrays,
            fit_folds
        )

        searches.extend([

            {
                "evaluation_fold": fold,
                **candidate
            }

            for candidate in candidates
        ])

        if best is None:

            policy = CASH

            description = "CASH"

        else:

            policy = create_policy(
                best["horizon"],
                best["threshold"]
            )

            description = (

                f"{best['horizon']}m | "

                f"Quantile {best['quantile']:.1%} | "

                f"P >= {best['threshold']:.4f}"
            )

        metrics = simulate(
            arrays[fold],
            policy
        )

        reports.append({

            "fold_id": fold,

            "policy": description,

            **metrics
        })

        print(f"\n========== FOLD {fold} ==========")

        print("Previous folds:", fit_folds)

        print("Selected policy:", description)

        print("Trades:", metrics["trades"])

        print(
            "Net P&L:",
            f"${metrics['net_pnl']:,.2f}"
        )

        print(
            "Return:",
            f"{metrics['return_pct']:+.4f}%"
        )

        print(
            "Realized drawdown:",
            f"{metrics['max_drawdown_pct']:.4f}%"
        )

        diagnostics.extend(

            ranking_diagnostic(
                arrays,
                fit_folds,
                fold
            )
        )

    return (
        pd.DataFrame(reports),
        pd.DataFrame(diagnostics),
        pd.DataFrame(searches)
    )


# 7. Main

if __name__ == "__main__":

    predictions, source = load_predictions()

    data = load_execution_paths(predictions)

    arrays = {

        fold: prepare_fold_arrays(

            data.loc[data["fold_id"] == fold]

        )

        for fold in [1, 2, 3, 4]
    }

    report, diagnostics, searches = (
        evaluate_walk_forward(arrays)
    )

    print("\n========== RANKING STRATEGY SUMMARY ==========")

    print(report.to_string(index=False))

    print(
        "\nTotal trades:",
        report["trades"].sum()
    )

    print(
        "Total net P&L across separate folds:",
        f"${report['net_pnl'].sum():,.2f}"
    )

    print(
        "Financial score:",
        financial_score(
            report.to_dict("records")
        )
    )

    # Fit final candidate on development folds only

    best, candidates = choose_strategy(
        arrays,
        [1, 2, 3, 4]
    )

    print("\n========== FINAL RANKING CANDIDATE ==========")

    if best is None:

        print("CASH")
        print("No active strategy passed selection.")

    else:

        print(json.dumps(best, indent=4))

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    folder = OUTPUT / run_id

    folder.mkdir(
        parents=True,
        exist_ok=False
    )

    report.to_csv(
        folder / "walk_forward_report.csv",
        index=False
    )

    diagnostics.to_csv(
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

    summary = {

        "source_calibration": str(source),

        "mode": "cash" if best is None else "ranking",

        "candidate": best,

        "minimum_trades_per_fit_fold": MIN_TRADES,

        "regression_filter": False
    }

    with (folder / "ranking_config.json").open("x") as file:

        json.dump(summary, file, indent=4)

    print("\nResults saved to:", folder)

    print("Holdout NPZ was not loaded.")
    print("Official portfolio was not modified.")
