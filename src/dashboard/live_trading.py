import json
import sqlite3
import sys
from collections import Counter

from pathlib import Path
from contextlib import closing

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from src.blockchain.ledger import HashLedger


DB = (
    ROOT /
    "results/operational/v5/official/delayed_live.sqlite3"
)

def session_of(block):
    """Use market time, never the delayed recording time."""
    payload = block["details"]["payload"]
    t = (payload["timestamp"] if block["event_type"] == "MARKET_MINUTE"
         else block["timestamp_utc"])
    return pd.Timestamp(t).tz_convert("America/New_York").date().isoformat()


def session_overview(blocks):
    """Summarize sessions actually present in the verified chain."""
    groups = {}
    kinds = {"MARKET_MINUTE", "PREDICTION", "STRATEGY_DECISION",
             "SIGNAL_SKIPPED", "PAPER_TRADE", "SESSION_CLOSED"}
    for block in blocks:
        kind = block["event_type"]
        if kind in kinds:
            groups.setdefault(session_of(block), Counter())[kind] += 1
    return {day: counts for day, counts in sorted(groups.items(), reverse=True)
            if counts["MARKET_MINUTE"]}


def policy_for_session(metadata, policy_changes, session):
    policy = metadata["policy"]
    activation = metadata["activation_utc"]
    config = {}
    for change in policy_changes:
        if change["effective_session"] <= session:
            policy = change["to_policy"]
            activation = change["activation_utc"]
            config = change.get("ranked_config", {})
    return policy, activation, config


def render():

    if not DB.is_file():

        st.info("Trading engine has not been started.")

        return

    try:

        with closing(
            sqlite3.connect(
                DB.resolve().as_uri() + "?mode=ro",
                uri=True
            )
        ) as db:

            db.execute("PRAGMA query_only = ON")

            rows = db.execute("""
                SELECT idx, block_json
                FROM blocks
                ORDER BY idx
            """).fetchall()

        blocks = [
            json.loads(raw)
            for _, raw in rows
        ]

        if not blocks:

            st.info("Waiting for initialization.")

            return

        ledger = HashLedger()

        ledger.blocks = blocks

        if not ledger.verify():

            st.error("Blockchain verification FAILED")

            return

        if not all(
            idx == i == blocks[i]["index"]
            for i, (idx, _) in enumerate(rows)
        ):

            st.error("Invalid blockchain sequence")

            return

        metadata = blocks[0]["details"]["payload"]

        policy_changes = [
            b["details"]["payload"]
            for b in blocks
            if b["event_type"] == "POLICY_CHANGED"
        ]

        effective_policy = (
            policy_changes[-1]["to_policy"]
            if policy_changes
            else metadata["policy"]
        )

        state = blocks[-1]["details"]["payload"]["state"]

    except Exception as error:

        st.error(
            f"Data unavailable: {type(error).__name__}: {error}"
        )

        return

    initial = state["initial_capital"]

    pnl = state["equity"] - initial

    st.success("Blockchain integrity: PASSED")

    activation = (policy_changes[-1]["activation_utc"]
                  if policy_changes else metadata["activation_utc"])
    st.write(
        "Current policy:", effective_policy,
        "| Activated (UTC):", activation
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Portfolio equity",
        f"${state['equity']:,.2f}",
        f"{pnl / initial * 100:.4f}%"
    )

    b.metric(
        "Available cash",
        f"${state['cash']:,.2f}"
    )

    c.metric(
        "Realized P&L",
        f"${state['realized_pnl']:,.2f}"
    )

    d.metric(
        "Unrealized P&L",
        f"${pnl - state['realized_pnl']:,.2f}"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Closed trades",
        len(state["trades"])
    )

    b.metric(
        "Blockchain blocks",
        len(blocks)
    )

    c.metric(
        "Max drawdown",
        f"{state['max_drawdown'] * 100:.4f}%"
    )

    d.metric(
        "Open position",
        "YES" if state["position"] else "NO"
    )

    st.caption(
        f"Market as-of: {state['as_of']}"
    )

    st.caption(
        "Last recorded at: "
        + blocks[-1]["details"]["recorded_at_utc"]
    )

    if state["as_of"]:

        age = (
            pd.Timestamp.now(tz="UTC")
            - pd.Timestamp(state["as_of"])
        ).total_seconds() / 60

        st.caption(
            f"Market data age: {age:.1f} minutes"
        )

    overview = session_overview(blocks)
    sessions = list(overview)
    selected = None
    selected_blocks = []
    selected_policy = None
    ranked = {}
    counts = Counter()

    if sessions:
        st.subheader("Session monitoring")
        follow = st.checkbox("Follow latest recorded session", value=True,
                             key="live_follow_latest_v2")
        selected = sessions[0] if follow else st.selectbox(
            "Trading session", sessions, key="live_session_manual_v2")
        st.caption(f"Selected session (New York trading date): {selected}. "
                   f"Latest recorded session: {sessions[0]}. All event times are UTC.")
        selected_blocks = [b for b in blocks if session_of(b) == selected]
        counts = overview[selected]
        selected_policy, _, ranked = policy_for_session(
            metadata, policy_changes, selected)
        st.write("Session policy:", selected_policy)
        if selected_policy == "ranked_fixed_v1" and ranked:
            st.caption(
                f"Decision interval: {ranked['decision_interval_min']} min | "
                f"Trading horizon: {ranked['horizon_min']} min | "
                f"Profit score threshold: {100 * ranked['profit_score_threshold']:.5f}% "
                "(not a calibrated guarantee of profit)"
            )
        a, b, c, d = st.columns(4)
        a.metric("SIP minute candles", counts["MARKET_MINUTE"])
        b.metric("Prediction events", counts["PREDICTION"])
        c.metric("Skipped signals", counts["SIGNAL_SKIPPED"])
        d.metric("BUY / SELL events", counts["PAPER_TRADE"])
        st.caption("Session closed" if counts["SESSION_CLOSED"] else
                   "No session-close event yet")
        if counts["SIGNAL_SKIPPED"]:
            st.warning(f"{counts['SIGNAL_SKIPPED']} signal(s) skipped on {selected}. "
                       "A skipped signal is not a HOLD decision. "
                       "See AI Predictions for ledger reasons; inspect the engine terminal "
                       "for detailed ingestion errors.")
        elif not counts["PREDICTION"]:
            st.info("No predictions recorded for this session yet.")
        with st.expander("Recorded sessions overview"):
            st.dataframe(pd.DataFrame([
                {"session": day, "policy": policy_for_session(metadata, policy_changes, day)[0],
                 "minutes": c["MARKET_MINUTE"], "predictions": c["PREDICTION"],
                 "decisions": c["STRATEGY_DECISION"], "skipped": c["SIGNAL_SKIPPED"],
                 "buy_sell_events": c["PAPER_TRADE"], "closed": bool(c["SESSION_CLOSED"])}
                for day, c in overview.items()
            ]), hide_index=True, use_container_width=True)
    else:
        st.info("No SIP market minutes have been recorded yet.")

    market_tab, portfolio_tab, prediction_tab, blockchain_tab = st.tabs([
        "Market & Trades",
        "Portfolio",
        "AI Predictions",
        "Blockchain Explorer"
    ])

    trade_events = [
        block
        for block in selected_blocks
        if block["event_type"] == "PAPER_TRADE"
    ]

    with market_tab:

        market_rows = [

            block["details"]["payload"]

            for block in selected_blocks

            if block["event_type"] == "MARKET_MINUTE"
        ]

        if market_rows:

            candles = pd.DataFrame(market_rows)

            candles["timestamp"] = pd.to_datetime(
                candles["timestamp"],
                utc=True
            )

            candles = candles.sort_values("timestamp")
            st.caption(f"{len(candles)} recorded SIP candles for {selected}.")

            fig = go.Figure()

            fig.add_trace(go.Candlestick(
                x=candles["timestamp"],
                open=candles["open"],
                high=candles["high"],
                low=candles["low"],
                close=candles["close"],
                name="INTC SIP"
            ))

            for event in trade_events:

                payload = event["details"]["payload"]

                execution = payload["execution"]

                side = payload["side"]

                t = pd.Timestamp(
                    event["timestamp_utc"]
                )

                if t.tz_convert(
                    "America/New_York"
                ).date().isoformat() != selected:

                    continue

                price = (
                    execution["entry_price"]
                    if side == "BUY"
                    else execution["exit_price"]
                )

                fig.add_trace(go.Scatter(
                    x=[t],
                    y=[price],
                    mode="markers+text",
                    text=[side],
                    textposition="top center",
                    marker={
                        "size": 14,
                        "color":
                            "#22c55e" if side == "BUY"
                            else "#ef4444",
                        "symbol":
                            "triangle-up" if side == "BUY"
                            else "triangle-down"
                    },
                    name=side
                ))

            fig.update_layout(
                height=550,
                template="plotly_dark",
                xaxis_rangeslider_visible=False,
                title=f"INTC - Delayed SIP Candlesticks - {selected}",
                xaxis_title="Market time (UTC)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        if state["position"]:

            st.subheader("Current open position")

            st.json(state["position"])

        else:

            st.info("No open position")

        st.subheader("Recorded BUY / SELL events - selected session")

        trade_rows = []

        for event in trade_events:

            payload = event["details"]["payload"]

            execution = payload["execution"]

            trade_rows.append({

                "market_time": event["timestamp_utc"],

                "recorded_at":
                    event["details"]["recorded_at_utc"],

                "side": payload["side"],

                "trade_id": execution["trade_id"],

                "quantity": execution["quantity"],

                "price": (
                    execution["entry_price"]
                    if payload["side"] == "BUY"
                    else execution["exit_price"]
                ),

                "net_pnl": execution.get("net_pnl"),

                "block_index": event["index"]
            })

        if trade_rows:
            st.dataframe(pd.DataFrame(trade_rows), use_container_width=True)
        else:
            st.info("No BUY or SELL event recorded for this session.")

    with portfolio_tab:

        st.caption("Portfolio history - entire official campaign (not session-filtered).")
        checkpoints = [

            block["details"]["payload"]["state"]

            for block in blocks

            if block["event_type"] == "MINUTE_CHECKPOINT"
        ]

        if checkpoints:

            history = pd.DataFrame(checkpoints)

            history["as_of"] = pd.to_datetime(
                history["as_of"],
                utc=True
            )

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=history["as_of"],
                y=history["equity"],
                mode="lines",
                name="Portfolio equity"
            ))

            fig.add_hline(
                y=initial,
                line_dash="dash",
                annotation_text="Initial capital"
            )

            fig.update_layout(
                template="plotly_dark",
                height=400,
                title="Virtual portfolio evolution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Closed trades")

        st.dataframe(
            pd.DataFrame(state["trades"]),
            use_container_width=True
        )

    with prediction_tab:

        predictions = []

        decisions = []

        skipped = []

        for block in selected_blocks:

            payload = block["details"]["payload"]

            if block["event_type"] == "SIGNAL_SKIPPED":
                skipped.append({
                    "signal_time_utc": block["timestamp_utc"],
                    "recorded_at_utc": block["details"]["recorded_at_utc"],
                    "reason": payload.get("reason", "UNKNOWN"),
                    "block_index": block["index"]
                })

            if block["event_type"] == "PREDICTION":

                for horizon, values in payload[
                    "predictions"
                ].items():

                    predictions.append({

                        "signal_time": payload["signal_time"],

                        "recorded_at":
                            block["details"]["recorded_at_utc"],

                        "horizon_min": int(horizon),

                        "ensemble_return_pct":
                            values["predicted_net_return"] * 100,

                        "profit_probability_pct":
                            values["profit_probability"] * 100,

                        "TCN_return_pct":
                            values["models"]["TCN"]["net_return"] * 100,

                        "GRU_return_pct":
                            values["models"]["GRU"]["net_return"] * 100
                    })

            if block["event_type"] == "STRATEGY_DECISION":

                decisions.append(payload)

        st.subheader("Model predictions - selected session")

        if predictions:
            frame = pd.DataFrame(predictions)
            st.dataframe(frame, use_container_width=True)
            if selected_policy == "ranked_fixed_v1" and ranked:
                h = ranked["horizon_min"]
                threshold = 100 * ranked["profit_score_threshold"]
                subset = frame.loc[frame["horizon_min"] == h].copy()
                subset["signal_time"] = pd.to_datetime(subset["signal_time"], utc=True)
                subset = subset.sort_values("signal_time")
                if not subset.empty:
                    fig = go.Figure(go.Scatter(
                        x=subset["signal_time"], y=subset["profit_probability_pct"],
                        mode="lines+markers", name=f"{h} min profit score"))
                    fig.add_hline(y=threshold, line_dash="dash",
                                  annotation_text=f"Threshold: {threshold:.5f}%")
                    fig.update_layout(template="plotly_dark", height=350,
                                      yaxis_title="Profit score (%)", xaxis_title="Signal (UTC)")
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption(f"{int((subset['profit_probability_pct'] >= threshold).sum())} "
                               "score(s) reached the threshold. Risk checks may still prevent BUY.")
        else:
            st.info("No predictions recorded for the selected session.")

        st.subheader("Strategy decisions")
        if decisions:
            st.dataframe(pd.DataFrame(decisions), use_container_width=True)
        else:
            st.info("No strategy decisions recorded for the selected session.")

        st.subheader("Skipped signals")
        if skipped:
            st.dataframe(pd.DataFrame(skipped), hide_index=True, use_container_width=True)
            st.caption("STALE_OR_UNAVAILABLE is a generic ledger reason. "
                       "It does not identify the underlying provider or exception.")
        else:
            st.info("No skipped signal recorded for the selected session.")

        from src.dashboard.prediction_evaluation import (
            render_prediction_evaluation
        )

        render_prediction_evaluation(selected_blocks)

    with blockchain_tab:

        st.caption("Full verified chain - all sessions, including policy transitions.")
        st.subheader("Blockchain event distribution")

        counts = pd.Series([
            block["event_type"]
            for block in blocks
        ]).value_counts()

        st.bar_chart(counts)

        events = pd.DataFrame([

            {
                "index": block["index"],
                "event_type": block["event_type"],
                "agent": block["details"]["agent"],
                "market_time": block["timestamp_utc"],
                "hash": block["hash"]
            }

            for block in blocks
        ])

        event_type = st.selectbox(
            "Filter event type",
            ["ALL"] + sorted(
                events["event_type"].unique().tolist()
            )
        )

        filtered = (
            events
            if event_type == "ALL"
            else events.loc[
                events["event_type"] == event_type
            ]
        )

        st.dataframe(
            filtered.sort_values(
                "index",
                ascending=False
            ),
            use_container_width=True
        )

        selected_block = st.selectbox(
            "Inspect block",
            filtered["index"].sort_values(
                ascending=False
            ).tolist()
        )

        st.json(blocks[selected_block])

        ledger_text = "\n".join(

            json.dumps(
                block,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False
            )

            for block in blocks

        ) + "\n"

        st.download_button(
            "Export verified blockchain JSONL",
            data=ledger_text,
            file_name="delayed_live_ledger.jsonl",
            mime="application/x-ndjson"
        )


def render_live_page():

    st.title("Invest AI V5 - Delayed SIP Trading")

    st.caption(
        "Virtual capital | INTC | SIP RAW | Delayed market clock"
    )

    if hasattr(st, "fragment"):
        st.fragment(run_every="15s")(render)()
    else:
        st.button("Refresh live data", key="live_refresh")
        render()
