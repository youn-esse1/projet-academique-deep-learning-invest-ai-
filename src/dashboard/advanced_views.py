
import hashlib
import json
import math
import sqlite3

from pathlib import Path
from contextlib import closing

import pandas as pd
import pandas_market_calendars as mcal
import numpy as np
import plotly.express as px
import streamlit as st

from src.blockchain.ledger import HashLedger


ROOT = Path(__file__).resolve().parents[2]

EXPERIMENTS = ROOT / "results/experiments/v5"

FINAL_MODELS = EXPERIMENTS / "final_models"

TUNING_ROOT = EXPERIMENTS / "tuning"

HOLDOUT_ROOT = EXPERIMENTS / "holdout_evaluation"

MARKET_ROOT = ROOT / "data/operational/v5/market_data/5m"

DEMO_ROOT = ROOT / "results/operational/v5/demo/ledgers"


# ==================================================
# 1. TRAINING AND VALIDATION
# ==================================================

def render_training(model_run_id):

    st.header("Training & Validation")

    folder = FINAL_MODELS / model_run_id

    st.caption(f"Frozen model run: {model_run_id}")

    # This split is documented for this specific frozen V5 run.
    if model_run_id == "20261127T040641047972Z":
        c1, c2, c3 = st.columns(3)
        c1.metric("Final training sessions", 410)
        c2.metric("Early-stopping sessions", 30)
        c3.metric("Untouched holdout sessions", 78)
        st.caption(
            "Training through 2026-06-24; early stopping through "
            "2026-08-06; final holdout 2026-08-07 to 2026-11-25. "
            "Split documented in the frozen V5 project context."
        )

    tcn_tab, gru_tab = st.tabs(["TCN", "GRU"])

    for model, tab in [
        ("TCN", tcn_tab),
        ("GRU", gru_tab)
    ]:

        with tab:

            path = folder / f"{model.lower()}_history.csv"

            if not path.is_file():

                st.warning(f"Missing training history: {path.name}")
                continue

            history = pd.read_csv(path).sort_values("epoch")

            if history.empty:

                st.warning("Empty training history.")
                continue

            best = history.loc[
                history["early_loss"].idxmin()
            ]

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Trained epochs",
                len(history)
            )

            c2.metric(
                "Minimum validation epoch",
                int(best["epoch"])
            )

            c3.metric(
                "Minimum validation loss",
                f"{best['early_loss']:.6f}"
            )

            c4.metric(
                "Final training loss",
                f"{history.iloc[-1]['train_loss']:.6f}"
            )

            losses = history.melt(
                id_vars="epoch",
                value_vars=["train_loss", "early_loss"],
                var_name="loss_type",
                value_name="loss"
            )

            losses["loss_type"] = losses["loss_type"].map({
                "train_loss": "Training",
                "early_loss": "Early stopping validation"
            })

            fig = px.line(
                losses,
                x="epoch",
                y="loss",
                color="loss_type",
                markers=True,
                title=f"{model} — Learning curves"
            )

            fig.add_vline(
                x=int(best["epoch"]),
                line_dash="dash",
                annotation_text="Minimum validation loss"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            components = px.line(
                history,
                x="epoch",
                y=[
                    "regression_loss",
                    "classification_loss"
                ],
                markers=True,
                title="Recorded regression and classification loss components"
            )

            st.plotly_chart(
                components,
                use_container_width=True
            )

            lr = px.line(
                history,
                x="epoch",
                y="learning_rate",
                markers=True,
                log_y=True,
                title="Learning rate evolution"
            )

            st.plotly_chart(
                lr,
                use_container_width=True
            )

            with st.expander("Raw training history"):

                st.dataframe(
                    history,
                    hide_index=True,
                    use_container_width=True
                )

    manifest_path = folder / "manifest.json"

    if manifest_path.is_file():

        with st.expander("Frozen model manifest"):

            st.json(
                json.loads(manifest_path.read_text())
            )

    st.caption(
        "These curves describe training and early-stopping "
        "validation, not final holdout performance."
    )


# ==================================================
# 2. OPTUNA
# ==================================================

def render_optuna(folder):

    model = st.selectbox(
        "Architecture",
        ["TCN", "GRU"],
        key="optuna_model"
    )

    path = folder / f"{model.lower()}_trials.csv"

    if not path.is_file():

        st.warning("Trial results unavailable.")
        return

    trials = pd.read_csv(path)

    required = {"number", "value", "state"}

    if not required.issubset(trials.columns):

        st.warning("Unexpected Optuna CSV schema.")
        st.dataframe(trials)
        return

    trials["value"] = pd.to_numeric(
        trials["value"],
        errors="coerce"
    )

    completed = trials.loc[
        trials["state"].astype(str).str.upper().eq("COMPLETE")
        & np.isfinite(trials["value"])
    ].sort_values("number").copy()

    c1, c2, c3 = st.columns(3)

    c1.metric("Total trials", len(trials))

    c2.metric("Completed trials", len(completed))

    c3.metric(
        "Pruned trials",
        int(
            trials["state"].astype(str)
            .str.upper().eq("PRUNED").sum()
        )
    )

    if not completed.empty:

        best = completed.loc[
            completed["value"].idxmax()
        ]

        c1, c2 = st.columns(2)

        c1.metric(
            "Best completed objective",
            f"{best['value']:.6f}"
        )

        c2.metric(
            "Best trial",
            int(best["number"])
        )

        completed["best_so_far"] = (
            completed["value"].cummax()
        )

        fig = px.scatter(
            trials,
            x="number",
            y="value",
            color="state",
            title=f"{model} — Optimization history"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        best_curve = px.line(
            completed,
            x="number",
            y="best_so_far",
            markers=True,
            title="Best completed objective over time"
        )

        st.plotly_chart(
            best_curve,
            use_container_width=True
        )

        parameters = [
            column
            for column in completed.columns
            if column.startswith("params_")
        ]

        if parameters:

            parameter = st.selectbox(
                "Analyze hyperparameter",
                parameters,
                key="optuna_parameter"
            )

            fig = px.scatter(
                completed,
                x=parameter,
                y="value",
                hover_data=["number"],
                title="Hyperparameter vs objective"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    states = (
        trials["state"]
        .value_counts()
        .rename_axis("state")
        .reset_index(name="count")
    )

    st.plotly_chart(
        px.bar(
            states,
            x="state",
            y="count",
            title="Trial status distribution"
        ),
        use_container_width=True
    )

    best_path = folder / f"best_{model.lower()}.json"

    if best_path.is_file():

        st.subheader("Saved best trial configuration")

        st.json(
            json.loads(best_path.read_text())
        )

    if "number" in trials.columns:

        trial_number = st.selectbox(
            "Explore trial training history",
            trials["number"].tolist()
        )

        trial_root = (
            folder
            / model.lower()
            / f"trial_{int(trial_number):04d}"
        )

        folds = sorted(
            trial_root.glob("fold_*/training_history.csv")
        )

        if folds:

            selected = st.selectbox(
                "Walk-forward fold",
                folds,
                format_func=lambda path: path.parent.name
            )

            fold_history = pd.read_csv(selected)

            columns = [
                column
                for column in ["train_loss", "early_loss"]
                if column in fold_history.columns
            ]

            if columns and "epoch" in fold_history:

                fig = px.line(
                    fold_history,
                    x="epoch",
                    y=columns,
                    markers=True,
                    title=f"Trial {trial_number} — {selected.parent.name}"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

    with st.expander("All Optuna trials"):

        st.dataframe(
            trials,
            hide_index=True,
            use_container_width=True
        )


# ==================================================
# 3. MLFLOW — READ ONLY
# ==================================================

def read_mlflow(path, query, params=()):

    uri = path.resolve().as_uri() + "?mode=ro"

    with closing(
        sqlite3.connect(uri, uri=True)
    ) as db:

        db.execute("PRAGMA query_only = ON")

        return pd.read_sql_query(
            query,
            db,
            params=params
        )


def render_mlflow(folder):

    path = folder / "mlflow.db"

    if not path.is_file():

        st.warning("MLflow database unavailable.")
        return

    try:

        runs = read_mlflow(
            path,
            """
            SELECT
                r.run_uuid,
                r.status,
                e.name AS experiment_name
            FROM runs r
            LEFT JOIN experiments e
                ON r.experiment_id = e.experiment_id
            """
        )

        if runs.empty:

            st.info("No MLflow runs found.")
            return

        st.metric("Tracked MLflow runs", len(runs))

        st.dataframe(
            runs,
            hide_index=True,
            use_container_width=True
        )

        run_id = st.selectbox(
            "Select MLflow run",
            runs["run_uuid"].tolist()
        )

        params = read_mlflow(
            path,
            """
            SELECT key, value
            FROM params
            WHERE run_uuid = ?
            ORDER BY key
            """,
            (run_id,)
        )

        metrics = read_mlflow(
            path,
            """
            SELECT key, value, step, timestamp
            FROM metrics
            WHERE run_uuid = ?
            ORDER BY step, timestamp
            """,
            (run_id,)
        )

        st.subheader("Run hyperparameters")

        st.dataframe(
            params,
            hide_index=True,
            use_container_width=True
        )

        if not metrics.empty:

            st.subheader("Recorded metrics")

            latest = (
                metrics
                .sort_values(["step", "timestamp"])
                .drop_duplicates("key", keep="last")
            )

            st.dataframe(
                latest[["key", "value", "step"]],
                hide_index=True,
                use_container_width=True
            )

            selected_metric = st.selectbox(
                "Metric history",
                sorted(metrics["key"].unique())
            )

            series = metrics.loc[
                metrics["key"] == selected_metric
            ]

            fig = px.line(
                series,
                x="step",
                y="value",
                markers=True,
                title=selected_metric
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    except Exception as error:

        st.error(f"MLflow read error: {error}")


def render_tuning():

    st.header("Optuna & MLflow")

    folders = sorted(
        TUNING_ROOT.glob("*/"),
        reverse=True
    )

    folders = [
        folder
        for folder in folders
        if (folder / "tcn_trials.csv").is_file()
    ]

    if not folders:

        st.warning("No tuning experiments available.")
        return

    folder = st.selectbox(
        "Tuning experiment",
        folders,
        format_func=lambda path: path.name
    )

    st.caption(
        "Each tuning run is displayed separately. "
        "The latest run is not automatically assumed "
        "to be the source of the frozen models."
    )

    summaries = []
    for architecture in ("TCN", "GRU"):
        trial_path = folder / f"{architecture.lower()}_trials.csv"
        if not trial_path.is_file():
            continue
        trial_data = pd.read_csv(trial_path)
        if not {"number", "value", "state"}.issubset(trial_data.columns):
            continue
        values = pd.to_numeric(trial_data["value"], errors="coerce")
        complete = trial_data["state"].astype(str).str.upper().eq("COMPLETE")
        valid = trial_data.loc[complete & np.isfinite(values)].copy()
        valid["value"] = values.loc[valid.index]
        if not valid.empty:
            best = valid.loc[valid["value"].idxmax()]
            summaries.append({
                "Architecture": architecture,
                "Trials": len(trial_data),
                "Completed": int(complete.sum()),
                "Best trial": int(best["number"]),
                "Best objective (max)": float(best["value"]),
            })
    if summaries:
        st.subheader("Tuning results by architecture")
        st.dataframe(pd.DataFrame(summaries), hide_index=True, use_container_width=True)
        st.caption(
            "Best completed objective uses the maximization convention "
            "of the existing Optuna view. Scores are comparable only if "
            "both studies used the same objective and evaluation protocol."
        )

    optuna_tab, mlflow_tab = st.tabs([
        "Optuna",
        "MLflow"
    ])

    with optuna_tab:

        render_optuna(folder)

    with mlflow_tab:

        render_mlflow(folder)


# ==================================================
# 4. HOLDOUT MODEL COMPARISON
# ==================================================

def render_model_comparison():

    st.header("Model Comparison")

    files = sorted(
        HOLDOUT_ROOT.glob("*/predictive_metrics.csv"),
        reverse=True
    )

    if not files:

        st.warning("Holdout metrics CSV not found.")
        return

    frozen_holdout = "20261127T040953044270Z"
    default_index = next(
        (i for i, item in enumerate(files) if item.parent.name == frozen_holdout),
        0,
    )
    path = st.selectbox(
        "Holdout evaluation",
        files,
        index=default_index,
        format_func=lambda path: path.parent.name
    )
    if path.parent.name == frozen_holdout:
        st.caption("Documented final V5 holdout evaluation.")
    else:
        st.warning("Other saved evaluation; not the documented final V5 holdout.")

    metrics = pd.read_csv(path)

    metrics.columns = [
        column.strip().lower()
        for column in metrics.columns
    ]

    st.caption(
        "Out-of-sample predictive evaluation. "
        "These metrics are not realized financial returns."
    )

    model_col = next(
        (
            column for column in [
                "model", "model_name", "architecture"
            ]
            if column in metrics.columns
        ),
        None
    )

    horizon_col = next(
        (
            column for column in [
                "horizon", "horizon_min", "horizon_minutes"
            ]
            if column in metrics.columns
        ),
        None
    )

    filtered = metrics.copy()

    # Keep different evaluation cohorts separate.

    for column in [
        "scope",
        "split",
        "subset",
        "cohort",
        "evaluation_scope",
        "evaluation",
        "sample_set",
        "window_size"
    ]:

        if column in filtered.columns:

            values = filtered[column].dropna().unique()

            if len(values) > 1:

                selected = st.selectbox(
                    column,
                    values,
                    key=f"comparison_{column}"
                )

                filtered = filtered.loc[
                    filtered[column] == selected
                ]

    st.dataframe(
        filtered,
        hide_index=True,
        use_container_width=True
    )

    if model_col is None or horizon_col is None:

        st.warning(
            "Model or horizon column not recognized. "
            "The original metrics table is shown above."
        )
        return

    numeric = [
        column
        for column in filtered.select_dtypes(
            include="number"
        ).columns
        if column not in [model_col, horizon_col]
        and column not in [
            "window_size",
            "n_samples",
            "samples",
            "count"
        ]
    ]

    if not numeric:

        st.info("No numeric metrics to plot.")
        return

    metric = st.selectbox(
        "Evaluation metric",
        numeric
    )

    if filtered.duplicated(
        [model_col, horizon_col]
    ).any():

        st.warning(
            "Multiple evaluation rows remain per model "
            "and horizon. No automatic averaging applied."
        )
        return

    chart_data = filtered.copy()

    chart_data[horizon_col] = (
        chart_data[horizon_col].astype(str)
    )

    fig = px.bar(
        chart_data,
        x=horizon_col,
        y=metric,
        color=model_col,
        barmode="group",
        title=f"Model comparison — {metric}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "A higher ROC-AUC or Average Precision does not "
        "automatically imply a profitable trading strategy."
    )


# ==================================================
# 5. BUY AND HOLD BENCHMARK
# ==================================================

def validate_session_bars(bars, session):
    """Validate complete regular-session five-minute OHLCV data, without mutation."""
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError(f"{session}: missing market columns: {sorted(missing)}")
    bars = bars.copy()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True, errors="raise")
    bars = bars.sort_values("timestamp").reset_index(drop=True)
    if bars["timestamp"].duplicated().any():
        raise ValueError(f"{session}: duplicate market timestamps")
    if "symbol" in bars.columns and not bars["symbol"].eq("INTC").all():
        raise ValueError(f"{session}: unexpected symbol")

    calendar = mcal.get_calendar("NASDAQ")
    schedule = calendar.schedule(start_date=session, end_date=session)
    if len(schedule) != 1:
        raise ValueError(f"{session}: not a NASDAQ trading session")
    market_open = schedule.iloc[0]["market_open"]
    market_close = schedule.iloc[0]["market_close"]
    expected = pd.date_range(market_open, market_close, freq="5min", inclusive="left")
    # Timestamp equality avoids datetime precision differences between pandas versions.
    if list(bars["timestamp"]) != list(expected):
        raise ValueError(
            f"{session}: incomplete or misaligned 5m session "
            f"({len(bars)} candles, expected {len(expected)})"
        )

    columns = ["open", "high", "low", "close", "volume"]
    for column in columns:
        bars[column] = pd.to_numeric(bars[column], errors="raise")
    if not np.isfinite(bars[columns].to_numpy(dtype=float)).all():
        raise ValueError(f"{session}: non-finite OHLCV values")
    prices = bars[["open", "high", "low", "close"]]
    if (prices <= 0).any().any() or (bars["volume"] < 0).any():
        raise ValueError(f"{session}: invalid price or volume")
    if (bars["high"] < prices.max(axis=1)).any() or (bars["low"] > prices.min(axis=1)).any():
        raise ValueError(f"{session}: inconsistent OHLC bounds")
    return bars


def render_benchmark(config, commits):

    st.header("Buy & Hold Benchmark")

    st.caption(
        "Hypothetical INTC investment compared with "
        "the official CASH portfolio."
    )

    if commits.empty:

        st.info(
            "The benchmark will become available "
            "after the first committed session."
        )
        return

    calendar = mcal.get_calendar("NASDAQ")
    expected_sessions = calendar.schedule(
        start_date=config["start_session"], end_date=config["end_session"]
    ).index.strftime("%Y-%m-%d").tolist()
    actual_sessions = commits.sort_values("session")["session"].tolist()
    if actual_sessions != expected_sessions[:len(actual_sessions)]:
        st.error("Committed sessions do not form the expected official calendar prefix.")
        return

    capital = float(config["initial_cash"])
    if not math.isfinite(capital) or capital <= 0:
        raise ValueError("Invalid initial capital")

    fee = 0.001
    slippage = 0.0005

    rows = []

    shares = None
    remaining_cash = None

    for commit in commits.sort_values(
        "session"
    ).itertuples(index=False):

        path = (
            MARKET_ROOT
            / f"session={commit.session}"
            / "INTC.csv"
        )

        if not path.is_file():

            st.error(f"Missing market data: {commit.session}")
            return

        bars = validate_session_bars(pd.read_csv(path), commit.session)

        if shares is None:

            entry_price = (
                float(bars.iloc[0]["open"])
                * (1 + slippage)
            )

            unit_cost = entry_price * (1 + fee)

            shares = math.floor(
                capital / unit_cost
            )

            remaining_cash = (
                capital - shares * unit_cost
            )

            rows.append({
                "time": bars.iloc[0]["timestamp"],
                "Official CASH": capital,
                "Buy & Hold": capital
            })

        close_price = float(
            bars.iloc[-1]["close"]
        )

        liquidation_value = (
            remaining_cash
            + shares
            * close_price
            * (1 - slippage)
            * (1 - fee)
        )

        rows.append({
            "time": (
                bars.iloc[-1]["timestamp"]
                + pd.Timedelta(minutes=5)
            ),
            "Official CASH": float(commit.equity),
            "Buy & Hold": liquidation_value
        })

    benchmark = pd.DataFrame(rows)

    benchmark_return = (
        benchmark["Buy & Hold"].iloc[-1]
        / capital - 1
    ) * 100

    official_return = (
        benchmark["Official CASH"].iloc[-1]
        / capital - 1
    ) * 100

    drawdown = (
        benchmark["Buy & Hold"]
        / benchmark["Buy & Hold"].cummax()
        - 1
    ) * 100

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Official return",
        f"{official_return:.2f}%"
    )

    c2.metric(
        "Buy & Hold return",
        f"{benchmark_return:.2f}%"
    )

    c3.metric(
        "Buy & Hold max. drawdown (session closes)",
        f"{drawdown.min():.2f}%"
    )

    st.caption(
        f"Benchmark position: {shares:,} whole shares; "
        f"residual cash: ${remaining_cash:,.2f}. "
        "The first point is the pre-purchase capital baseline."
    )

    fig = px.line(
        benchmark,
        x="time",
        y=["Official CASH", "Buy & Hold"],
        markers=True,
        title="Official portfolio vs Buy & Hold",
        labels={"value": "Portfolio value (USD)"}
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        benchmark,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Benchmark: whole shares purchased at the first "
        "session opening price, 0.1% fee and 0.05% slippage "
        "per side, held overnight. Marked at estimated "
        "liquidation value. Drawdown uses session closes. "
        "Dividends and corporate actions are excluded. "
        "No benchmark transaction affects the official portfolio."
    )


# ==================================================
# 6. MULTI-AGENT VISUALIZATION
# ==================================================

def render_agent_flow(events, predictions, decisions, ledger_error=None):
    st.subheader("Multi-Agent Architecture")

    if ledger_error:
        st.warning("Agent activity unavailable: selected ledger verification failed.")
        return
    if events.empty:
        st.info("No verified official events available yet.")
        return

    agents = [
        ("Prediction", "TCN + GRU forecasts", "PREDICTION"),
        ("Strategy", "Policy and decision", "STRATEGY_DECISION"),
        ("Risk", "Risk and position sizing", "RISK_DECISION"),
        ("Execution", "Virtual trade events", "PAPER_TRADE"),
    ]
    columns = st.columns(4)
    for column, (name, role, event_type) in zip(columns, agents):
        with column:
            with st.container(border=True):
                st.markdown(f"### {name}")
                st.caption(role)
                st.metric("Recorded events", int(events["event_type"].eq(event_type).sum()))

    st.markdown("**Prediction → Strategy → Risk → Execution → Blockchain**")
    st.info(
        "Official CASH branch: Prediction → Strategy (HOLD) → audit. "
        "No BUY order reaches risk assessment or trade execution. "
        "Execution still advances the market clock and tracks the portfolio. "
        "See Trading Demo for the separate BUY/SELL branch."
    )

    counts = events["event_type"].value_counts().rename_axis("event_type").reset_index(name="count")
    st.plotly_chart(
        px.bar(counts, x="event_type", y="count", title="Recorded agent activity"),
        use_container_width=True,
        key="agent_activity_counts",
    )

    if predictions.empty or decisions.empty:
        st.info("No verified prediction and decision pair in this session.")
        return

    signals = predictions["signal_time"].drop_duplicates().sort_values(ascending=False).tolist()
    signal = st.selectbox("Inspect a specific signal (UTC)", signals, key="agent_signal_detail")
    signal_predictions = predictions.loc[predictions["signal_time"] == signal].sort_values("horizon")
    signal_decisions = decisions.loc[decisions["signal_time"] == signal]
    st.subheader("Decision trace")
    st.dataframe(
        signal_predictions[["horizon", "net_return_pct", "profit_probability_pct", "tcn_return_pct", "gru_return_pct"]],
        hide_index=True,
        use_container_width=True,
    )
    if len(signal_decisions) == 1:
        decision = signal_decisions.iloc[0]
        st.write(f"Strategy decision: **{decision['action']}**")
        st.write("Recorded reason:", decision["reason"])
        if decision["action"] == "HOLD":
            st.caption("No risk approval or paper trade is implied by a HOLD decision.")

    if "signal_time" in events.columns:
        linked_times = pd.to_datetime(events["signal_time"], utc=True, errors="coerce")
        linked = events.loc[linked_times.eq(signal)]
        if not linked.empty:
            st.markdown("**Blockchain events explicitly linked to this signal**")
            st.dataframe(
                linked[["index", "timestamp", "agent", "event_type", "hash"]],
                hide_index=True,
                use_container_width=True,
            )
            st.caption("Use the block index or hash in the Blockchain tab for the full payload.")
        else:
            st.caption("No event payload contains an explicit matching signal timestamp.")
    with st.expander("Complete verified session timeline"):
        st.dataframe(events, hide_index=True, use_container_width=True)


# ==================================================
# 7. INTERACTIVE BLOCKCHAIN EXPLORER
# ==================================================

def render_block_explorer(blocks, key):
    st.subheader("Inspect blockchain block")
    if not blocks:
        st.info("No blocks available.")
        return

    def agent_of(block):
        return str(block.get("details", {}).get("agent") or "System")

    def prev_hash_of(block):
        return str(block.get("previous_hash", block.get("prev_hash", "Unavailable")))

    def timestamp_of(block):
        return block.get("timestamp_utc", block.get("timestamp"))

    filters = st.columns(2)
    with filters[0]:
        event_filter = st.multiselect(
            "Event type", sorted({str(b.get("event_type", "UNKNOWN")) for b in blocks}),
            key=f"{key}_explorer_types",
        )
    with filters[1]:
        agent_filter = st.multiselect(
            "Agent", sorted({agent_of(b) for b in blocks}), key=f"{key}_explorer_agents",
        )
    search = st.text_input(
        "Search block index, hash or previous hash",
        key=f"{key}_explorer_search",
    ).strip().lower()
    matches = []
    for i, block in enumerate(blocks):
        if event_filter and str(block.get("event_type", "UNKNOWN")) not in event_filter:
            continue
        if agent_filter and agent_of(block) not in agent_filter:
            continue
        if search and not (
            search == str(block.get("index", i)).lower()
            or search in str(block.get("hash", "")).lower()
            or search in prev_hash_of(block).lower()
        ):
            continue
        matches.append(i)
    st.caption(f"{len(matches)} / {len(blocks)} blocks match")
    if not matches:
        st.info("No matching block.")
        return

    st.dataframe(pd.DataFrame([
        {
            "index": blocks[i].get("index", i),
            "timestamp": timestamp_of(blocks[i]),
            "agent": agent_of(blocks[i]),
            "event_type": blocks[i].get("event_type"),
            "hash": blocks[i].get("hash"),
        }
        for i in matches
    ]), hide_index=True, use_container_width=True)

    position = st.selectbox(
        "Select block", matches,
        format_func=lambda i: f"Block {blocks[i].get('index', i)} — {blocks[i].get('event_type', 'UNKNOWN')}",
        key=f"{key}_block",
    )
    block = blocks[position]
    st.markdown("**Chain neighbors (full ledger order, not filtered order)**")
    for column, i, label in zip(st.columns(3), [position - 1, position, position + 1], ["Previous", "Selected", "Next"]):
        with column:
            if 0 <= i < len(blocks):
                neighbor = blocks[i]
                st.caption(label)
                st.write(f"Block {neighbor.get('index', i)} · {neighbor.get('event_type', 'UNKNOWN')}")
                st.code(str(neighbor.get("hash", "Unavailable"))[:16], language="text")
            else:
                st.caption(f"{label}: none")
    st.write("Block hash")
    st.code(str(block.get("hash", "Unavailable")), language="text")
    st.write("Previous block hash")
    st.code(prev_hash_of(block), language="text")
    st.write("Timestamp:", timestamp_of(block))
    st.write("Agent:", agent_of(block))
    st.markdown("**Complete recorded block and payload**")
    st.json(block)


# ==================================================
# 8. SEPARATE TRADING DEMO
# ==================================================

def render_demo():

    st.header("Trading Demo")

    st.warning(
        "Synthetic BUY/SELL demonstration. "
        "Completely separate from the official CASH portfolio."
    )

    files = sorted(
        DEMO_ROOT.rglob("*.jsonl"),
        reverse=True
    )

    if not files:

        st.info(
            "Generate a demo using the following command "
            "in your GPU environment."
        )

        st.code(
            ".venv-v5-gpu/bin/python "
            "-m src.simulation.run_demo_v5",
            language="bash"
        )

        return

    path = st.selectbox(
        "Demo ledger",
        files,
        format_func=lambda path: str(
            path.relative_to(DEMO_ROOT)
        )
    )

    try:

        resolved = path.resolve()
        if DEMO_ROOT.resolve() not in resolved.parents:
            raise ValueError("Invalid demo ledger location")
        content = resolved.read_bytes()
        HashLedger.load_jsonl(resolved)
        if resolved.read_bytes() != content:
            raise ValueError("Demo ledger changed during verification")

        blocks = [
            json.loads(line)
            for line in content.decode("utf-8").splitlines()
            if line.strip()
        ]
        if not blocks:
            raise ValueError("Empty demo ledger")

        trades = []
        timeline = []

        scoped_blocks = 0
        for position, block in enumerate(blocks):

            details = block.get("details", {})
            if str(block["event_type"]).upper() == "GENESIS":
                timeline.append({
                    "index": block.get("index", position),
                    "timestamp": block.get("timestamp_utc", block.get("timestamp")),
                    "event_type": block["event_type"],
                    "agent": details.get("agent", "System"),
                })
                continue

            if details.get("portfolio_scope") != "demo":

                raise ValueError(
                    "Non-demo ledger detected"
                )

            scoped_blocks += 1
            payload = details.get("payload", {})

            if "event_type" in payload and "payload" in payload:

                payload = payload["payload"]

            timeline.append({
                "index": block.get("index", position),
                "timestamp": block.get("timestamp_utc", block.get("timestamp")),
                "event_type": block["event_type"],
                "agent": details.get("agent")
            })

            if block["event_type"] == "PAPER_TRADE":

                trades.append(payload)

        if not scoped_blocks:
            raise ValueError("No demo-scoped events in ledger")
        st.success("Demo hash chain and event scope verified.")
        st.caption("Computed file SHA-256 (not an independently committed checksum).")
        st.code(hashlib.sha256(content).hexdigest(), language="text")

        c1, c2 = st.columns(2)

        c1.metric("Blockchain blocks", len(blocks))

        c2.metric("Paper trade events", len(trades))

        st.subheader("Virtual BUY / SELL executions")
        if not trades:
            st.warning("No paper trade events recorded in this demo ledger.")
        stop_count = sum(row["event_type"] == "STOP_LOSS_TRIGGERED" for row in timeline)
        st.metric("Recorded stop-loss events", stop_count)

        if trades:

            st.dataframe(
                pd.json_normalize(trades),
                hide_index=True,
                use_container_width=True
            )

        st.subheader("Multi-agent event timeline")

        st.dataframe(
            pd.DataFrame(timeline),
            hide_index=True,
            use_container_width=True
        )

        render_block_explorer(
            blocks,
            key="demo"
        )

    except Exception as error:

        st.error(f"Demo ledger error: {error}")
