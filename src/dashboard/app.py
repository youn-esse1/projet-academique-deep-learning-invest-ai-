
import hashlib
import json
import sqlite3
import sys

from contextlib import closing
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from src.blockchain.ledger import HashLedger

from src.dashboard.advanced_views import (
    render_training,
    render_tuning,
    render_model_comparison,
    render_benchmark,
    render_agent_flow,
    render_block_explorer,
    render_demo,
    validate_session_bars
)


OFFICIAL_ROOT = (
    ROOT / "results/operational/v5/official"
)

STATE_PATH = OFFICIAL_ROOT / "state.sqlite3"

LEDGER_ROOT = OFFICIAL_ROOT / "ledgers"

MARKET_ROOT = (
    ROOT / "data/operational/v5/market_data/5m"
)


st.set_page_config(
    page_title="Invest AI | V5",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. DASHBOARD STYLE
# ==================================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1600px;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 18px;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 600;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }

    .stTabs [data-baseweb="tab"] {
        height: 48px;
        border-radius: 6px;
        padding-left: 12px;
        padding-right: 12px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 3. READ-ONLY SQLITE ACCESS
# ==================================================

def load_state():

    if not STATE_PATH.is_file():

        raise FileNotFoundError(
            f"Official state not found: {STATE_PATH}"
        )

    uri = STATE_PATH.as_uri() + "?mode=ro"

    with closing(
        sqlite3.connect(
            uri,
            uri=True,
            timeout=10
        )
    ) as db:

        db.execute("PRAGMA query_only = ON")

        db.execute("BEGIN")

        config_frame = pd.read_sql_query(
            """
            SELECT *
            FROM simulation_config
            WHERE id = 1
            """,
            db
        )

        if config_frame.empty:

            raise ValueError(
                "Simulation configuration unavailable"
            )

        config = config_frame.iloc[0].to_dict()

        commits = pd.read_sql_query(
            """
            SELECT *
            FROM session_commits
            ORDER BY session
            """,
            db
        )

    return config, commits


# ==================================================
# 4. MARKET CALENDAR
# ==================================================

def load_calendar(config, commits):

    calendar = mcal.get_calendar("NASDAQ")

    schedule = calendar.schedule(
        start_date=config["start_session"],
        end_date=config["end_session"]
    )

    schedule = schedule.reset_index()

    schedule = schedule.rename(
        columns={
            schedule.columns[0]: "session"
        }
    )

    schedule["session"] = (
        schedule["session"]
        .dt.strftime("%Y-%m-%d")
    )

    completed = set(
        commits["session"]
    )

    schedule["status"] = schedule["session"].map(
        lambda session: (
            "COMMITTED"
            if session in completed
            else "PENDING"
        )
    )

    schedule["duration_minutes"] = (
        schedule["market_close"]
        - schedule["market_open"]
    ).dt.total_seconds() / 60

    schedule["session_type"] = (
        schedule["duration_minutes"]
        .map(
            lambda duration: (
                "Early close"
                if duration < 390
                else "Normal"
            )
        )
    )

    return schedule


# ==================================================
# 5. MARKET DATA
# ==================================================

def load_market_data(session):

    path = (
        MARKET_ROOT
        / f"session={session}"
        / "INTC.csv"
    )

    if not path.is_file():

        raise FileNotFoundError(path)

    return validate_session_bars(pd.read_csv(path), session)


# ==================================================
# 6. BLOCKCHAIN INTEGRITY
# ==================================================

def load_ledger(commit):

    path = (
        LEDGER_ROOT
        / commit["ledger_path"]
    ).resolve()

    if LEDGER_ROOT.resolve() not in path.parents:

        raise ValueError(
            "Invalid blockchain location"
        )

    if not path.is_file():

        raise FileNotFoundError(path)

    content = path.read_bytes()

    actual_hash = hashlib.sha256(
        content
    ).hexdigest()

    if actual_hash != commit["ledger_sha256"]:

        raise ValueError(
            "Ledger SHA-256 mismatch"
        )

    # Verify the original blockchain hash chain

    HashLedger.load_jsonl(path)

    # Ensure the file did not change during verification

    if path.read_bytes() != content:

        raise ValueError(
            "Ledger changed during verification"
        )

    blocks = [
        json.loads(line)
        for line in content.decode("utf-8").splitlines()
        if line.strip()
    ]

    if not blocks:

        raise ValueError(
            "Empty blockchain ledger"
        )

    return blocks, actual_hash, content


# ==================================================
# 7. EXTRACT AGENT EVENTS AND PREDICTIONS
# ==================================================

def extract_events(blocks):

    events = []

    predictions = []

    decisions = []

    for position, block in enumerate(blocks):

        event_type = block["event_type"]

        details = block.get(
            "details", {}
        )

        portfolio_scope = details.get(
            "portfolio_scope"
        )

        # Support an optional genesis block

        is_genesis = (
            event_type.upper() == "GENESIS"
        )

        if (
            not is_genesis
            and portfolio_scope != "official"
        ):

            raise ValueError(
                "Invalid official portfolio scope"
            )

        payload = details.get(
            "payload", {}
        )

        # Support the orchestrator event envelope

        if (
            isinstance(payload, dict)
            and "payload" in payload
            and "event_type" in payload
        ):

            payload = payload["payload"]

        events.append({

            "index": block.get(
                "index", position
            ),

            "timestamp": block.get(
                "timestamp_utc",
                block.get("timestamp")
            ),

            "agent": details.get(
                "agent", "System"
            ),

            "event_type": event_type,

            "signal_time": payload.get("signal_time") if isinstance(payload, dict) else None,

            "hash": block["hash"]

        })

        # ------------------------------------------
        # Prediction Agent
        # ------------------------------------------

        if event_type == "PREDICTION":

            for horizon, values in payload[
                "predictions"
            ].items():

                predictions.append({

                    "signal_time":
                        payload["signal_time"],

                    "horizon":
                        int(horizon),

                    "net_return_pct":
                        values["predicted_net_return"] * 100,

                    "profit_probability_pct":
                        values["profit_probability"] * 100,

                    "tcn_return_pct":
                        values["models"]["TCN"]["net_return"] * 100,

                    "gru_return_pct":
                        values["models"]["GRU"]["net_return"] * 100,

                    "tcn_probability_pct":
                        values["models"]["TCN"]["probability"] * 100,

                    "gru_probability_pct":
                        values["models"]["GRU"]["probability"] * 100

                })

        # ------------------------------------------
        # Strategy Agent
        # ------------------------------------------

        elif event_type == "STRATEGY_DECISION":

            decisions.append({

                "signal_time":
                    payload["signal_time"],

                "action":
                    payload["action"],

                "reason":
                    payload["reason"],

                "horizon":
                    payload.get("horizon_min"),

                "predicted_net_return":
                    payload.get("predicted_net_return"),

                "profit_probability":
                    payload.get("profit_probability")

            })

    return (
        pd.DataFrame(events),
        pd.DataFrame(predictions),
        pd.DataFrame(decisions)
    )


# ==================================================
# 8. LOAD SIMULATION STATE
# ==================================================


def render_history():
    try:

        config, commits = load_state()

        schedule = load_calendar(
            config,
            commits
        )

        if schedule.empty:

            raise ValueError(
                "Empty simulation calendar"
            )

    except Exception as error:

        st.error(
            f"Unable to load simulation: {error}"
        )

        st.code(
            ".venv-v5-gpu/bin/python "
            "-m src.simulation.run_official_v5",
            language="bash"
        )

        st.stop()


    # ==================================================
    # 9. PORTFOLIO METRICS
    # ==================================================

    initial_cash = float(
        config["initial_cash"]
    )

    cash = (
        float(commits.iloc[-1]["cash"])
        if not commits.empty
        else initial_cash
    )

    equity = (
        float(commits.iloc[-1]["equity"])
        if not commits.empty
        else initial_cash
    )

    total_trades = int(
        commits["trade_count"].sum()
    )

    total_signals = int(
        commits["signal_count"].sum()
    )

    performance = (
        equity / initial_cash - 1
    ) * 100

    completed_count = len(commits)

    session_count = len(schedule)

    progress = completed_count / session_count

    pending = schedule.loc[
        schedule["status"] == "PENDING"
    ]

    next_session = (
        pending.iloc[0]
        if not pending.empty
        else None
    )


    # ==================================================
    # 10. SIDEBAR
    # ==================================================



    st.sidebar.caption(
        "Autonomous Financial Intelligence"
    )

    st.sidebar.divider()

    st.sidebar.markdown(
        "### System configuration"
    )

    st.sidebar.write(
        f"Asset: **{config['ticker']}**"
    )

    st.sidebar.write(
        "**Model version:** V5"
    )

    st.sidebar.write(
        "**Architecture:** TCN + GRU"
    )

    st.sidebar.write(
        f"Policy: **{config['policy']}**"
    )

    st.sidebar.write(
        "**Mode:** Archived CASH replay"
    )

    st.sidebar.divider()

    st.sidebar.markdown(
        "### Simulation period"
    )

    st.sidebar.write(
        f"Start: {config['start_session']}"
    )

    st.sidebar.write(
        f"End: {config['end_session']}"
    )

    st.sidebar.write(
        f"Progress: {completed_count}/{session_count}"
    )

    if next_session is not None:

        st.sidebar.write(
            f"First uncommitted legacy session: **{next_session['session']}**"
        )

    else:

        st.sidebar.success(
            "Simulation completed"
        )

    st.sidebar.divider()


    # ==================================================
    # 11. SESSION SELECTION
    # ==================================================

    selected_session = None

    selected_commit = None

    if not commits.empty:

        selected_session = st.sidebar.selectbox(

            "Select committed session",

            commits["session"].tolist()[::-1]

        )

        selected_commit = commits.loc[
            commits["session"] == selected_session
        ].iloc[0]

    else:

        st.sidebar.info(
            "No completed session yet."
        )

    st.sidebar.button(
        "Refresh dashboard",
        use_container_width=True
    )

    st.sidebar.divider()

    st.sidebar.caption(
        "Read-only access"
    )

    st.sidebar.caption(
        "Virtual capital — No real orders"
    )

    with st.sidebar.expander(
        "Model identity"
    ):

        st.code(
            config["model_run_id"],
            language="text"
        )


    # ==================================================
    # 12. MAIN HEADER
    # ==================================================

    st.title(
        "Invest AI — Financial Intelligence Platform"
    )

    st.caption(
        "Deep Learning · Autonomous Agents · "
        "Market Data · Blockchain"
    )


    # ==================================================
    # 13. MAIN KPIs
    # ==================================================

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Historical Equity",
        f"${equity:,.2f}"
    )

    c2.metric(
        "Historical Cash",
        f"${cash:,.2f}"
    )

    c3.metric(
        "Historical Return",
        f"{performance:.2f}%"
    )

    c4.metric(
        "Prediction Signals",
        total_signals
    )

    c5.metric(
        "Executed Trades",
        total_trades
    )

    st.progress(

        progress,

        text=(
            f"Legacy replay progress: "
            f"{completed_count}/{session_count} sessions"
        )

    )


    # ==================================================
    # 14. SIMULATION STATUS
    # ==================================================

    st.info(
        "Historical CASH replay only. Current portfolio and trades: "
        "select Live Trading in the sidebar. Do not restart the old replay."
    )


    # ==================================================
    # 15. LOAD SELECTED SESSION EVENTS
    # ==================================================

    events = pd.DataFrame()

    predictions = pd.DataFrame()

    decisions = pd.DataFrame()

    blocks = []

    ledger_hash = None
    ledger_bytes = None

    ledger_error = None

    expected_signals = 0


    if selected_session is not None:

        try:

            blocks, ledger_hash, ledger_bytes = load_ledger(
                selected_commit
            )

            events, predictions, decisions = extract_events(
                blocks
            )

            expected_signals = int(
                selected_commit["signal_count"]
            )

            if len(predictions) != expected_signals * 3:

                raise ValueError(
                    "Prediction count mismatch"
                )

            if len(decisions) != expected_signals:

                raise ValueError(
                    "Strategy decision count mismatch"
                )

            if not predictions.empty:

                predictions["signal_time"] = pd.to_datetime(
                    predictions["signal_time"],
                    utc=True
                )

                if predictions.duplicated(
                    ["signal_time", "horizon"]
                ).any():

                    raise ValueError(
                        "Duplicate prediction signal"
                    )

                horizons = predictions.groupby(
                    "signal_time"
                )["horizon"].agg(set)

                if not horizons.map(
                    lambda values: values == {15, 30, 60}
                ).all():

                    raise ValueError(
                        "Invalid prediction horizons"
                    )

                predictions["horizon_label"] = (
                    predictions["horizon"].astype(str)
                    + " minutes"
                )

                predictions = predictions.sort_values(
                    ["signal_time", "horizon"]
                )

            if not decisions.empty:

                decisions["signal_time"] = pd.to_datetime(
                    decisions["signal_time"],
                    utc=True
                )

                if decisions["signal_time"].duplicated().any():

                    raise ValueError(
                        "Duplicate strategy decision"
                    )

                if not decisions["action"].eq("HOLD").all():

                    raise ValueError(
                        "Official CASH policy violation"
                    )

                if set(decisions["signal_time"]) != set(
                    predictions["signal_time"]
                ):

                    raise ValueError(
                        "Prediction and decision timestamps differ"
                    )

            if (
                not events.empty
                and events["event_type"].eq("PAPER_TRADE").any()
            ):

                raise ValueError(
                    "Unexpected official paper trade"
                )

        except Exception as error:

            ledger_error = str(error)

            events = pd.DataFrame()

            predictions = pd.DataFrame()

            decisions = pd.DataFrame()


    # ==================================================
    # 16. DASHBOARD TABS
    # ==================================================

    (
        overview,
        market,
        agents,
        blockchain,
        training,
        tuning,
        comparison,
        benchmark,
        demo
    ) = st.tabs([

        "Overview",

        "Market Data",

        "AI & Agents",

        "Blockchain",

        "Training",

        "Optuna & MLflow",

        "Model Comparison",

        "Buy & Hold",

        "Trading Demo"

    ])


    # ==================================================
    # 17. OVERVIEW
    # ==================================================

    with overview:

        st.header(
            "Portfolio Overview"
        )

        left, right = st.columns([2, 1])

        with left:

            st.subheader(
                "Portfolio equity evolution"
            )

            if commits.empty:

                st.info(
                    "The official portfolio is initialized. "
                    "No trading session has been committed yet."
                )

            else:

                fig = px.line(

                    commits,

                    x="session",

                    y="equity",

                    markers=True,

                    labels={

                        "session": "Trading session",

                        "equity": "Equity (USD)"

                    }

                )

                fig.add_hline(

                    y=initial_cash,

                    line_dash="dash",

                    annotation_text="Initial capital"

                )

                fig.update_layout(height=350)
                fig.update_yaxes(tickformat=",.0f")
                if commits["equity"].nunique() == 1:
                    flat_equity = float(commits["equity"].iloc[0])
                    margin = max(abs(flat_equity) * 0.01, 1.0)
                    fig.update_yaxes(range=[flat_equity - margin, flat_equity + margin])

                st.plotly_chart(

                    fig,

                    use_container_width=True,

                    key="overview_equity"

                )

        with right:

            st.subheader(
                "Portfolio allocation"
            )

            position_value = max(
                equity - cash,
                0
            )

            allocation = pd.DataFrame({

                "Asset": [
                    "Cash",
                    "INTC"
                ],

                "Value": [
                    cash,
                    position_value
                ]

            })

            fig = px.pie(

                allocation.loc[allocation["Value"] > 0],

                names="Asset",

                values="Value",

                hole=0.65

            )

            fig.update_layout(
                height=350
            )

            st.plotly_chart(

                fig,

                use_container_width=True,

                key="overview_allocation"

            )

        st.divider()

        st.subheader(
            "Official simulation calendar"
        )

        st.dataframe(

            schedule[[
                "session",
                "market_open",
                "market_close",
                "session_type",
                "status"
            ]],

            hide_index=True,

            use_container_width=True

        )

        st.subheader(
            "Completed sessions"
        )

        if commits.empty:

            st.info(
                "No committed sessions available."
            )

        else:

            st.dataframe(

                commits[[

                    "session",

                    "cash",

                    "equity",

                    "trade_count",

                    "signal_count",

                    "committed_at"

                ]],

                hide_index=True,

                use_container_width=True

            )

        st.divider()

        st.subheader(
            "Official trading policy"
        )

        st.markdown(
            """
            The V5 official simulation uses a **CASH policy**.

            The prediction models continue generating forecasts,
            but no BUY orders are submitted.

            This policy was frozen after historical evaluation,
            because the tested trading strategies did not provide
            sufficiently robust evidence of profitability.
            """
        )


    # ==================================================
    # 18. MARKET DATA
    # ==================================================

    with market:

        st.header(
            "Intel Corporation — INTC"
        )

        if selected_session is None:

            st.info(
                "Market data will appear after the "
                "first committed session."
            )

        else:

            try:

                bars = load_market_data(
                    selected_session
                )

                opening = float(
                    bars.iloc[0]["open"]
                )

                closing_price = float(
                    bars.iloc[-1]["close"]
                )

                session_high = float(
                    bars["high"].max()
                )

                session_low = float(
                    bars["low"].min()
                )

                session_return = (
                    closing_price / opening - 1
                ) * 100

                m1, m2, m3, m4, m5 = st.columns(5)

                m1.metric(
                    "Session Open",
                    f"${opening:.2f}"
                )

                m2.metric(
                    "Session Close",
                    f"${closing_price:.2f}"
                )

                m3.metric(
                    "Session High",
                    f"${session_high:.2f}"
                )

                m4.metric(
                    "Session Low",
                    f"${session_low:.2f}"
                )

                m5.metric(
                    "Price Return",
                    f"{session_return:.2f}%"
                )

                # Candlestick chart

                fig = go.Figure(

                    data=[

                        go.Candlestick(

                            x=bars["timestamp"],

                            open=bars["open"],

                            high=bars["high"],

                            low=bars["low"],

                            close=bars["close"],

                            name="INTC"

                        )

                    ]

                )

                fig.update_layout(

                    title=(
                        f"INTC — 5-minute candles "
                        f"— {selected_session}"
                    ),

                    xaxis_title="UTC Time",

                    yaxis_title="Price (USD)",

                    xaxis_rangeslider_visible=False,

                    height=550

                )

                st.plotly_chart(

                    fig,

                    use_container_width=True,

                    key="market_candles"

                )

                # Trading volume

                volume_chart = px.bar(

                    bars,

                    x="timestamp",

                    y="volume",

                    title="Intraday trading volume",

                    labels={

                        "timestamp": "UTC Time",

                        "volume": "Volume"

                    }

                )

                st.plotly_chart(

                    volume_chart,

                    use_container_width=True,

                    key="market_volume"

                )

                st.subheader(
                    "Market data table"
                )

                st.dataframe(

                    bars,

                    hide_index=True,

                    use_container_width=True

                )

                st.download_button(

                    "Export market data CSV",

                    bars.to_csv(index=False),

                    file_name=(
                        f"INTC_{selected_session}_5m.csv"
                    ),

                    mime="text/csv"

                )

            except Exception as error:

                st.error(
                    f"Market data error: {error}"
                )


    # ==================================================
    # 19. AI AND MULTI-AGENT SYSTEM
    # ==================================================

    with agents:

        st.header(
            "Artificial Intelligence & Autonomous Agents"
        )

        render_agent_flow(events, predictions, decisions, ledger_error=ledger_error)

        st.divider()

        st.subheader(
            "V5 Ensemble Predictions"
        )

        if selected_session is None:

            st.info(
                "No official predictions available yet."
            )

        elif ledger_error:

            st.error(
                f"Ledger verification error: {ledger_error}"
            )

        elif not predictions.empty:

            # Prediction metrics

            latest_signal = predictions[
                "signal_time"
            ].max()

            latest = predictions.loc[
                predictions["signal_time"] == latest_signal
            ]

            st.caption(
                f"Latest signal: {latest_signal}"
            )

            columns = st.columns(3)

            for column, horizon in zip(
                columns, [15, 30, 60]
            ):

                row = latest.loc[
                    latest["horizon"] == horizon
                ].iloc[0]

                with column:

                    st.markdown(
                        f"### {horizon} minutes"
                    )

                    st.metric(

                        "Predicted net return",

                        f"{row['net_return_pct']:.4f}%"

                    )

                    st.metric(

                        "Probability of profit",

                        f"{row['profit_probability_pct']:.2f}%"

                    )

            st.divider()

            # Ensemble net return predictions

            return_chart = px.line(

                predictions,

                x="signal_time",

                y="net_return_pct",

                color="horizon_label",

                markers=True,

                title="Ensemble predicted net returns",

                labels={

                    "signal_time": "Signal time (UTC)",

                    "net_return_pct": "Predicted return (%)",

                    "horizon_label": "Horizon"

                }

            )

            return_chart.add_hline(

                y=0,

                line_dash="dash"

            )

            st.plotly_chart(

                return_chart,

                use_container_width=True,

                key="ensemble_returns"

            )

            # Ensemble profit probabilities

            probability_chart = px.line(

                predictions,

                x="signal_time",

                y="profit_probability_pct",

                color="horizon_label",

                markers=True,

                title="Ensemble probability of profit",

                labels={

                    "signal_time": "Signal time (UTC)",

                    "profit_probability_pct": "Probability (%)"

                }

            )

            probability_chart.update_yaxes(
                range=[0, 100]
            )

            st.plotly_chart(

                probability_chart,

                use_container_width=True,

                key="ensemble_probabilities"

            )

            # Individual model comparison

            st.subheader(
                "TCN vs GRU vs Ensemble"
            )

            horizon = st.selectbox(

                "Prediction horizon",

                [15, 30, 60],

                key="agent_prediction_horizon"

            )

            horizon_data = predictions.loc[
                predictions["horizon"] == horizon
            ]

            return_comparison = px.line(

                horizon_data,

                x="signal_time",

                y=[

                    "tcn_return_pct",

                    "gru_return_pct",

                    "net_return_pct"

                ],

                markers=True,

                title=(
                    f"Model return predictions "
                    f"— {horizon} minutes"
                ),

                labels={

                    "value": "Predicted return (%)",

                    "variable": "Model"

                }

            )

            return_comparison.add_hline(

                y=0,

                line_dash="dash"

            )

            st.plotly_chart(

                return_comparison,

                use_container_width=True,

                key="model_return_comparison"

            )

            probability_comparison = px.line(

                horizon_data,

                x="signal_time",

                y=[

                    "tcn_probability_pct",

                    "gru_probability_pct",

                    "profit_probability_pct"

                ],

                markers=True,

                title=(
                    f"Model profit probabilities "
                    f"— {horizon} minutes"
                ),

                labels={

                    "value": "Probability (%)",

                    "variable": "Model"

                }

            )

            probability_comparison.update_yaxes(
                range=[0, 100]
            )

            st.plotly_chart(

                probability_comparison,

                use_container_width=True,

                key="model_probability_comparison"

            )

            st.divider()

            # Strategy Agent decisions

            st.subheader(
                "Strategy Agent decisions"
            )

            action_counts = (

                decisions["action"]

                .value_counts()

                .rename_axis("action")

                .reset_index(name="count")

            )

            st.plotly_chart(

                px.bar(

                    action_counts,

                    x="action",

                    y="count",

                    title="Strategy decision distribution"

                ),

                use_container_width=True,

                key="strategy_distribution"

            )

            st.dataframe(

                decisions,

                hide_index=True,

                use_container_width=True

            )

            st.subheader(
                "All prediction details"
            )

            st.dataframe(

                predictions,

                hide_index=True,

                use_container_width=True

            )

            st.download_button(

                "Export predictions CSV",

                predictions.to_csv(index=False),

                file_name=(
                    f"predictions_{selected_session}.csv"
                ),

                mime="text/csv"

            )

            st.caption(
                "All displayed predictions are model outputs, "
                "not realized returns or guaranteed profits."
            )


    # ==================================================
    # 20. BLOCKCHAIN EXPLORER
    # ==================================================

    with blockchain:

        st.header(
            "Blockchain Audit Trail"
        )

        st.caption(
            "Local SHA-256 hash-chain ledger"
        )

        if selected_session is None:

            st.info(
                "No committed blockchain ledger available yet."
            )

        elif ledger_error:

            st.error(
                f"Blockchain integrity error: {ledger_error}"
            )

        else:

            st.success(
                f"Selected session {selected_session}: hash chain and committed file SHA-256 verified."
            )

            b1, b2, b3 = st.columns(3)

            b1.metric(

                "Total blocks",

                len(blocks)

            )

            b2.metric(

                "Prediction events",

                expected_signals

            )

            b3.metric(

                "Paper trades",

                int(
                    events["event_type"]
                    .eq("PAPER_TRADE").sum()
                )

            )

            st.subheader(
                "Ledger SHA-256"
            )

            st.code(

                ledger_hash,

                language="text"

            )

            st.subheader(
                "Blockchain event distribution"
            )

            event_counts = (

                events["event_type"]

                .value_counts()

                .rename_axis("event_type")

                .reset_index(name="count")

            )

            event_chart = px.bar(

                event_counts,

                x="event_type",

                y="count",

                color="event_type",

                title="Recorded blockchain events"

            )

            event_chart.update_layout(
                showlegend=False
            )

            st.plotly_chart(

                event_chart,

                use_container_width=True,

                key="blockchain_event_distribution"

            )

            # Filter blockchain events

            st.subheader(
                "Blockchain event log"
            )

            event_filter = st.multiselect(

                "Filter event types",

                events["event_type"]
                .unique().tolist(),

                key="official_event_filter"

            )

            filtered = events.copy()

            if event_filter:

                filtered = filtered.loc[

                    filtered["event_type"].isin(
                        event_filter
                    )

                ]

            st.dataframe(

                filtered,

                hide_index=True,

                use_container_width=True

            )

            # Interactive block inspection

            st.divider()

            render_block_explorer(

                blocks,

                key="official"

            )

            st.download_button(

                "Export verified blockchain",

                ledger_bytes,

                file_name=(
                    f"official_ledger_{selected_session}.jsonl"
                ),

                mime="application/jsonl"

            )


        st.divider()
        st.subheader("Audit all committed ledger files")
        st.caption("Checks the SQLite-referenced ledger files and their hash chains, not uncommitted files or orphan ledgers.")
        if st.button("Verify all committed ledgers", key="all_ledger_audit", disabled=commits.empty):
            audit_rows = []
            for _, commit in commits.iterrows():
                try:
                    checked_blocks, digest, _ = load_ledger(commit)
                    audit_rows.append({"session": commit["session"], "status": "PASSED", "blocks": len(checked_blocks), "sha256": digest})
                except Exception as error:
                    audit_rows.append({"session": commit["session"], "status": "FAILED", "error": str(error)})
            audit_frame = pd.DataFrame(audit_rows)
            if audit_frame["status"].eq("PASSED").all():
                st.success("All committed ledger files and hash chains verified.")
            else:
                st.error("At least one committed ledger failed verification.")
            st.dataframe(audit_frame, hide_index=True, use_container_width=True)


    # ==================================================
    # 21. TRAINING AND VALIDATION
    # ==================================================

    with training:

        try:

            render_training(
                config["model_run_id"]
            )

        except Exception as error:

            st.error(
                f"Training visualization error: {error}"
            )


    # ==================================================
    # 22. OPTUNA AND MLFLOW
    # ==================================================

    with tuning:

        try:

            render_tuning()

        except Exception as error:

            st.error(
                f"Tuning visualization error: {error}"
            )


    # ==================================================
    # 23. HOLDOUT MODEL COMPARISON
    # ==================================================

    with comparison:

        try:

            render_model_comparison()

        except Exception as error:

            st.error(
                f"Model comparison error: {error}"
            )


    # ==================================================
    # 24. BUY AND HOLD BENCHMARK
    # ==================================================

    with benchmark:

        try:

            render_benchmark(
                config,
                commits
            )

        except Exception as error:

            st.error(
                f"Benchmark error: {error}"
            )


    # ==================================================
    # 25. SYNTHETIC TRADING DEMONSTRATION
    # ==================================================

    with demo:

        try:

            render_demo()

        except Exception as error:

            st.error(
                f"Trading demo error: {error}"
            )


    # ==================================================
    # 26. FOOTER
    # ==================================================

    st.divider()

    st.caption(
        "INVEST AI V5 | Deep Learning, "
        "Autonomous Agents & Blockchain"
    )

    st.caption(
        "Academic financial simulation — GSTR S3. "
        "All capital and transactions are virtual."
    )

    st.caption(
        "Official simulation, historical experiments and "
        "synthetic trading demonstrations are kept separate."
    )



def render_strategy_comparison():

    import json
    import pandas as pd
    import streamlit as st
    from pathlib import Path

    st.title("Strategy Comparison")

    st.warning(
        "Exploratory development backtests. "
        "Not independent out-of-sample validation."
    )

    root = Path(
        "results/experiments/v5/hybrid_strategy"
    )

    runs = {
        15: "20261201T013313384414Z",
        30: "20261201T012858653289Z",
        60: "20261201T013334932380Z"
    }

    summaries = []
    histories = {}

    for horizon, run in runs.items():

        folder = root / run

        config = json.loads(
            (folder / "config.json").read_text()
        )

        if config["horizon_min"] != horizon:
            st.error(f"Horizon mismatch: {run}")
            return

        df = pd.read_csv(folder / "summary.csv")

        df["horizon_min"] = horizon

        summaries.append(df)

        histories[horizon] = pd.read_csv(
            folder / "daily_equity.csv"
        )

    results = pd.concat(
        summaries,
        ignore_index=True
    )

    st.subheader("Net Return by Horizon")

    comparison = results.pivot(
        index="horizon_min",
        columns="policy",
        values="return_pct"
    )

    st.bar_chart(comparison)

    st.subheader("Financial Performance")

    st.dataframe(
        results.round(5),
        hide_index=True,
        use_container_width=True
    )

    horizon = st.selectbox(
        "Select horizon (minutes)",
        [15, 30, 60],
        index=2
    )

    st.subheader("Portfolio Evolution")

    history = histories[horizon].copy()

    history["session"] = pd.to_datetime(
        history["session"]
    )

    equity = history.pivot(
        index="session",
        columns="policy",
        values="equity"
    )

    st.line_chart(equity)

    selected = results[
        results["horizon_min"] == horizon
    ]

    st.subheader("Risk and Performance")

    for _, row in selected.iterrows():

        st.markdown(f"**{row['policy']}**")

        a, b, c, d = st.columns(4)

        a.metric(
            "Final equity",
            f"${row['final_equity']:,.2f}"
        )

        b.metric(
            "Net P&L",
            f"${row['net_pnl']:,.2f}"
        )

        c.metric(
            "Max drawdown",
            f"{row['max_drawdown_pct']:.3f}%"
        )

        d.metric(
            "Closed trades",
            int(row["closed_trades"])
        )

    st.info(
        "No tested active strategy achieved "
        "positive net returns on this development sample."
    )

    st.caption(
        "Frozen V5 models | 60 development sessions | "
        "SIP RAW | HLC3 VWAP proxy | Fees included"
    )


st.sidebar.title("INVEST AI")

page = st.sidebar.radio(
    "Navigation",
    ["Live Trading", "Research & History", "Strategy Comparison"],
    key="invest_ai_navigation"
)

if page == "Live Trading":

    from src.dashboard.live_trading import render_live_page

    st.sidebar.caption(
        "INTC | Delayed SIP | Virtual capital"
    )

    render_live_page()

elif page == "Strategy Comparison":

    render_strategy_comparison()

else:

    render_history()
