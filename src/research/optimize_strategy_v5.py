
import json
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


# 1. Configuration

ROOT = Path("results/experiments/v5/calibration")

DATA_LABELS = Path(
    "data/processed/intel_profit_labels_v5.csv"
)

OUTPUT = Path("results/experiments/v5/strategy")

HORIZONS = [15, 30, 60]

INITIAL_CAPITAL = 1_000_000

FEE = 0.001
SLIPPAGE = 0.0005
STOP_LOSS = 0.015

MAX_ALLOCATION = 0.20
RISK_PER_TRADE = 0.005

MAX_DAILY_LOSS = 0.02
MAX_DRAWDOWN = 0.10

MIN_TRADES = 5


# 2. Strategy configuration

@dataclass(frozen=True)
class Policy:

    mode: str

    probability_threshold: float

    minimum_return: float


CASH = Policy("cash", 0.0, 0.0)

FIXED = Policy("dynamic", 0.40, 0.0)


def create_policies():

    policies = [CASH]

    for mode in ["15", "30", "60", "dynamic"]:

        for probability in [0.20, 0.30, 0.40, 0.50, 0.60]:

            for minimum_return in [0.0, 0.001]:

                policies.append(
                    Policy(
                        mode,
                        probability,
                        minimum_return
                    )
                )

    return policies


def describe(policy):

    if policy.mode == "cash":
        return "CASH"

    return (
        f"{policy.mode} | "
        f"P >= {policy.probability_threshold:.0%} | "
        f"R > {policy.minimum_return:.2%}"
    )


# 3. Load development predictions

def load_predictions():

    runs = sorted([
        folder for folder in ROOT.iterdir()
        if folder.is_dir()
        and (folder / "strategy_oof_predictions.csv").exists()
        and (folder / "calibration_config.json").exists()
    ])

    if not runs:
        raise FileNotFoundError("No calibration results")

    source = runs[-1].resolve()

    with (source / "calibration_config.json").open() as file:

        config = json.load(file)

    assert config["use_calibration"] is False

    assert config["tcn_weight"] == 0.5
    assert config["gru_weight"] == 0.5

    df = pd.read_csv(
        source / "strategy_oof_predictions.csv"
    )

    df["signal_time"] = pd.to_datetime(
        df["signal_time"],
        utc=True
    )

    df["session"] = pd.to_datetime(
        df["session"]
    )

    df = df.sort_values(
        "signal_time"
    ).reset_index(drop=True)

    assert not df["signal_time"].duplicated().any()

    assert sorted(df["fold_id"].unique()) == [1, 2, 3, 4]

    assert (
        df["session"] < pd.Timestamp("2026-08-07")
    ).all()

    for horizon in HORIZONS:

        np.testing.assert_allclose(
            df[f"strategy_probability_{horizon}m"],
            df[f"equal_probability_{horizon}m"]
        )

        np.testing.assert_allclose(
            df[f"strategy_return_{horizon}m"],
            df[f"equal_return_{horizon}m"]
        )

    print("Source calibration:", source)
    print("Development predictions:", len(df))

    return df, source


# 4. Match predictions with execution labels

def load_execution_paths(predictions):

    wanted = pd.DatetimeIndex(
        predictions["signal_time"]
    )

    frames = []

    columns = [
        "signal_time",
        "entry_time",
        "exit_observed_at",
        "planned_exit_time",
        "horizon_min",
        "entry_price",
        "buy_fill",
        "sell_fill",
        "stop_price",
        "net_return",
        "exit_reason"
    ]

    for chunk in pd.read_csv(
        DATA_LABELS,
        usecols=columns,
        chunksize=20000
    ):

        chunk["signal_time"] = pd.to_datetime(
            chunk["signal_time"],
            utc=True
        )

        chunk = chunk.loc[
            chunk["signal_time"].isin(wanted)
        ].copy()

        frames.append(chunk)

    labels = pd.concat(
        frames,
        ignore_index=True
    )

    for column in [
        "entry_time",
        "exit_observed_at",
        "planned_exit_time"
    ]:

        labels[column] = pd.to_datetime(
            labels[column],
            utc=True
        )

    assert len(labels) == len(predictions) * 3

    assert not labels.duplicated(
        ["signal_time", "horizon_min"]
    ).any()

    df = predictions.copy()

    for horizon in HORIZONS:

        paths = labels.loc[
            labels["horizon_min"] == horizon
        ].copy()

        paths = paths.drop(columns=["horizon_min"])

        paths = paths.rename(columns={
            column: f"{column}_{horizon}m"
            for column in paths.columns
            if column != "signal_time"
        })

        df = df.merge(
            paths,
            on="signal_time",
            how="left",
            validate="one_to_one"
        )

        suffix = f"_{horizon}m"

        assert (
            df["entry_time" + suffix]
            == df["signal_time"] + pd.Timedelta(minutes=1)
        ).all()

        assert (
            df["exit_observed_at" + suffix]
            <= df["planned_exit_time" + suffix]
        ).all()

        entry_cost = (
            df["buy_fill" + suffix] * (1 + FEE)
        )

        exit_proceeds = (
            df["sell_fill" + suffix] * (1 - FEE)
        )

        stop_proceeds = (
            df["stop_price" + suffix]
            * (1 - SLIPPAGE)
            * (1 - FEE)
        )

        df["entry_cost" + suffix] = entry_cost

        df["exit_proceeds" + suffix] = exit_proceeds

        df["planned_loss" + suffix] = (
            entry_cost - stop_proceeds
        )

        # Financial consistency checks

        np.testing.assert_allclose(
            df["stop_price" + suffix],
            df["buy_fill" + suffix] * (1 - STOP_LOSS)
        )

        np.testing.assert_allclose(
            exit_proceeds / entry_cost - 1,
            df["actual_return" + suffix],
            rtol=1e-6,
            atol=1e-8
        )

    assert len(df) == len(predictions)

    print("Execution paths verified.")

    return df


# 5. Prepare arrays for simulation

def prepare_fold_arrays(df):

    def matrix(prefix):

        return df[
            [f"{prefix}_{h}m" for h in HORIZONS]
        ].to_numpy(dtype=float)

    exit_times = np.column_stack([

        df[f"exit_observed_at_{h}m"].to_numpy(
            dtype="datetime64[ns]"
        )

        for h in HORIZONS
    ])

    return {
        "signals": df["signal_time"].to_numpy(
            dtype="datetime64[ns]"
        ),

        "sessions": df["session"].to_numpy(),

        "returns": matrix("strategy_return"),

        "probabilities": matrix("strategy_probability"),

        "entry_costs": matrix("entry_cost"),

        "exit_proceeds": matrix("exit_proceeds"),

        "planned_losses": matrix("planned_loss"),

        "exit_times": exit_times
    }


# 6. Make decisions using predictions only

def select_horizons(data, policy):

    returns = data["returns"]
    probabilities = data["probabilities"]

    eligible = (
        (probabilities >= policy.probability_threshold)
        & (returns > policy.minimum_return)
    )

    if policy.mode == "cash":

        eligible[:] = False

    elif policy.mode != "dynamic":

        for i, horizon in enumerate(HORIZONS):

            if str(horizon) != policy.mode:
                eligible[:, i] = False

    scores = np.where(
        eligible,
        returns,
        -np.inf
    )

    selected = scores.argmax(axis=1)

    candidates = eligible.any(axis=1)

    return candidates, selected


# 7. Sequential strategy research simulation

def simulate(data, policy):

    equity = float(INITIAL_CAPITAL)

    peak = equity

    max_drawdown = 0.0

    trade_pnls = []

    day = None
    day_start_equity = equity

    next_allowed = data["signals"][0]

    candidates, horizons = select_horizons(
        data,
        policy
    )

    for i in np.flatnonzero(candidates):

        signal_time = data["signals"][i]

        # One position at a time

        if signal_time < next_allowed:
            continue

        session = data["sessions"][i]

        if day != session:

            day = session

            day_start_equity = equity

        # Realized-equity risk limits

        if equity <= day_start_equity * (1 - MAX_DAILY_LOSS):
            continue

        if 1 - equity / peak >= MAX_DRAWDOWN:
            break

        # Horizon already selected from predictions

        h = horizons[i]

        # Size the position at the simulated entry time.
        # No future exit price is used for position sizing.

        cost = data["entry_costs"][i, h]

        planned_loss = data["planned_losses"][i, h]

        assert cost > 0
        assert planned_loss > 0

        quantity_by_allocation = int(
            equity * MAX_ALLOCATION / cost
        )

        quantity_by_risk = int(
            equity * RISK_PER_TRADE / planned_loss
        )

        quantity = min(
            quantity_by_allocation,
            quantity_by_risk
        )

        if quantity <= 0:
            continue

        # Realize the hypothetical trade outcome

        proceeds = data["exit_proceeds"][i, h]

        pnl = quantity * (proceeds - cost)

        equity += pnl

        trade_pnls.append(pnl)

        peak = max(peak, equity)

        drawdown = 1 - equity / peak

        max_drawdown = max(
            max_drawdown,
            drawdown
        )

        # The next decision cannot use the updated equity
        # before the current trade's exit is observable.

        next_allowed = data["exit_times"][i, h]

        assert next_allowed > signal_time

    pnls = np.asarray(trade_pnls, dtype=float)

    total_pnl = float(pnls.sum())

    np.testing.assert_allclose(
        equity,
        INITIAL_CAPITAL + total_pnl,
        atol=1e-6
    )

    return {
        "trades": len(pnls),

        "final_equity": float(equity),

        "net_pnl": total_pnl,

        "return_pct": float(
            (equity / INITIAL_CAPITAL - 1) * 100
        ),

        "max_drawdown_pct": float(
            max_drawdown * 100
        ),

        "win_rate": float(
            (pnls > 0).mean()
        ) if len(pnls) else None,

        "best_trade_pnl": float(
            pnls.max()
        ) if len(pnls) else 0.0,

        "pnl_without_best_trade": float(
            total_pnl - pnls.max()
        ) if len(pnls) else 0.0
    }


# 8. Financial optimization objective

def financial_score(metrics):

    returns = np.array([
        row["return_pct"]
        for row in metrics
    ])

    drawdowns = np.array([
        row["max_drawdown_pct"]
        for row in metrics
    ])

    return float(
        returns.mean()
        - 0.50 * returns.std()
        - 0.25 * drawdowns.mean()
    )


# 9. Select policy on historical folds

def choose_policy(policies, results, fit_folds):

    best_policy = CASH
    best_score = 0.0

    for policy in policies:

        if policy == CASH:
            continue

        metrics = [
            results[(fold, policy)]
            for fold in fit_folds
        ]

        if any(
            row["trades"] < MIN_TRADES
            for row in metrics
        ):
            continue

        score = financial_score(metrics)

        if score > best_score:

            best_policy = policy

            best_score = score

    return best_policy, best_score


# 10. Prediction diagnostics

def display_predictions(df):

    print("\n========== SIGNAL DIAGNOSTICS ==========")

    for horizon in HORIZONS:

        returns = df[
            f"strategy_return_{horizon}m"
        ]

        probabilities = df[
            f"strategy_probability_{horizon}m"
        ]

        print(f"\nHorizon: {horizon}m")

        print(
            "Positive predicted net returns:",
            int((returns > 0).sum())
        )

        print(
            "Mean predicted return:",
            f"{returns.mean():.4%}"
        )

        print(
            "Maximum predicted return:",
            f"{returns.max():.4%}"
        )

        print(
            "Probability quantiles:",
            probabilities.quantile(
                [0.50, 0.90, 0.99, 1.0]
            ).round(4).to_dict()
        )


# 11. Main

if __name__ == "__main__":

    predictions, source = load_predictions()

    display_predictions(predictions)

    data = load_execution_paths(predictions)

    policies = create_policies()

    print("\nPolicies:", len(policies))

    results = {}

    rows = []

    for fold in [1, 2, 3, 4]:

        frame = data.loc[
            data["fold_id"] == fold
        ]

        arrays = prepare_fold_arrays(frame)

        for policy in policies:

            metrics = simulate(arrays, policy)

            results[(fold, policy)] = metrics

            rows.append({
                "fold_id": fold,
                **asdict(policy),
                **metrics
            })

        print(f"Fold {fold}: simulations completed.")

    # Chronological strategy selection

    report = []

    print("\n========== STRATEGY WALK-FORWARD ==========")

    for fold in [2, 3, 4]:

        fit_folds = list(range(1, fold))

        policy, fit_score = choose_policy(
            policies,
            results,
            fit_folds
        )

        metrics = results[(fold, policy)]

        print(f"\nFold {fold}")

        print("Previous folds:", fit_folds)

        print("Selected policy:", describe(policy))

        print("Trades:", metrics["trades"])

        print(
            "Net P&L:",
            f"${metrics['net_pnl']:,.2f}"
        )

        print(
            "Net return:",
            f"{metrics['return_pct']:+.4f}%"
        )

        print(
            "Realized drawdown:",
            f"{metrics['max_drawdown_pct']:.4f}%"
        )

        for name, candidate in [
            ("optimized", policy),
            ("fixed", FIXED),
            ("cash", CASH)
        ]:

            report.append({
                "fold_id": fold,
                "method": name,
                "policy": describe(candidate),
                **results[(fold, candidate)]
            })

    report = pd.DataFrame(report)

    print("\n========== STRATEGY COMPARISON ==========")

    comparison = report.groupby("method").agg(
        mean_return_pct=("return_pct", "mean"),
        mean_drawdown_pct=("max_drawdown_pct", "mean"),
        total_trades=("trades", "sum"),
        total_net_pnl=("net_pnl", "sum")
    )

    print(comparison.to_string())

    # Candidate fitted on all development folds

    final_policy, score = choose_policy(
        policies,
        results,
        [1, 2, 3, 4]
    )

    print("\n========== FINAL STRATEGY CANDIDATE ==========")

    print(describe(final_policy))

    print("Development fitted score:", score)

    final_metrics = []

    for fold in [1, 2, 3, 4]:

        metrics = results[(fold, final_policy)]

        final_metrics.append({
            "fold_id": fold,
            **metrics
        })

    final_report = pd.DataFrame(final_metrics)

    print(final_report.to_string(index=False))

    # Preserve experiment results

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    folder = OUTPUT / run_id

    folder.mkdir(parents=True, exist_ok=False)

    pd.DataFrame(rows).to_csv(
        folder / "candidate_results.csv",
        index=False
    )

    report.to_csv(
        folder / "walk_forward_report.csv",
        index=False
    )

    final_report.to_csv(
        folder / "final_candidate_report.csv",
        index=False
    )

    config = {
        "source_calibration_run": str(source),

        "policy": asdict(final_policy),

        "development_fitted_score": score,

        "initial_capital": INITIAL_CAPITAL,

        "max_allocation": MAX_ALLOCATION,

        "risk_per_trade": RISK_PER_TRADE,

        "stop_loss": STOP_LOSS,

        "max_daily_loss": MAX_DAILY_LOSS,

        "max_drawdown": MAX_DRAWDOWN,

        "fee": FEE,

        "slippage": SLIPPAGE,

        "minimum_trades_per_fit_fold": MIN_TRADES
    }

    with (folder / "strategy_config.json").open("x") as file:

        json.dump(config, file, indent=4)

    print("\nResults saved to:", folder)

    print("Holdout NPZ was not loaded.")
    print("Official portfolio was not modified.")
