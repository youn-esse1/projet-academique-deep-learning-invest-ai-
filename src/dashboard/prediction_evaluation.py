import math
import pandas as pd

FEE = 0.001
SLIPPAGE = 0.0005
STOP = 0.015

MINUTE = pd.Timedelta(minutes=1)

MODELS = ("TCN", "GRU", "Ensemble")


# 1. Compute the observed net return

def observed_return(bars, signal, horizon, as_of):

    entry = signal + MINUTE
    end = signal + horizon * MINUTE

    if as_of is None or as_of < end:
        return {"status": "PENDING"}

    window = pd.date_range(
        entry,
        end - MINUTE,
        freq="1min"
    )

    if any(t not in bars for t in window):
        return {"status": "MISSING_DATA"}

    raw_entry = float(bars[entry]["open"])

    buy_fill = raw_entry * (1 + SLIPPAGE)

    cost = buy_fill * (1 + FEE)

    stop_price = buy_fill * (1 - STOP)

    raw_exit = float(bars[window[-1]]["close"])

    exit_time = end
    reason = "TIME_EXIT"

    for t in window:

        b = bars[t]

        if float(b["open"]) <= stop_price:

            raw_exit = float(b["open"])
            reason = "STOP_GAP"

        elif float(b["low"]) <= stop_price:

            raw_exit = stop_price
            reason = "STOP_LOSS"

        else:

            continue

        exit_time = t + MINUTE
        break

    proceeds = (
        raw_exit
        * (1 - SLIPPAGE)
        * (1 - FEE)
    )

    return {
        "status": "EVALUATED",
        "entry_time": entry,
        "exit_observed_at": exit_time,
        "entry_price": raw_entry,
        "exit_price": raw_exit,
        "exit_reason": reason,
        "actual_return_pct": (proceeds / cost - 1) * 100
    }


# 2. Extract predictions and market data

def evaluate(blocks):

    bars = {}
    as_of = None
    forecasts = []
    seen = set()

    for block in blocks:

        kind = block["event_type"]

        payload = block["details"]["payload"]

        if kind == "MARKET_MINUTE":

            t = pd.Timestamp(payload["timestamp"])

            o, h, l, c = (
                float(payload[k])
                for k in ("open", "high", "low", "close")
            )

            if (
                t in bars
                or t.tzinfo is None
                or t != t.floor("min")
                or not all(
                    math.isfinite(x) and x > 0
                    for x in (o, h, l, c)
                )
                or not l <= min(o, c) <= max(o, c) <= h
            ):
                raise ValueError(
                    f"Invalid or duplicate candle: {t}"
                )

            bars[t] = payload

        elif kind == "MINUTE_CHECKPOINT":

            as_of = pd.Timestamp(
                payload["state"]["as_of"]
            )

        elif kind == "PREDICTION":

            forecasts.append((
                payload,
                block["details"]["recorded_at_utc"]
            ))

    rows = []

    for payload, recorded_at in forecasts:

        signal = pd.Timestamp(payload["signal_time"])

        for key, v in payload["predictions"].items():

            horizon = int(key)
            identity = (signal, horizon)

            if (
                horizon not in (15, 30, 60)
                or identity in seen
            ):
                raise ValueError(
                    f"Invalid or duplicate forecast: {identity}"
                )

            seen.add(identity)

            actual = observed_return(
                bars,
                signal,
                horizon,
                as_of
            )

            for model in MODELS:

                if model == "Ensemble":

                    pred = v["predicted_net_return"]
                    p = v["profit_probability"]

                else:

                    pred = v["models"][model]["net_return"]
                    p = v["models"][model]["probability"]

                pred, p = float(pred), float(p)

                if (
                    not math.isfinite(pred)
                    or not 0 <= p <= 1
                ):
                    raise ValueError("Invalid model forecast")

                row = {
                    "signal_time": signal,
                    "recorded_at": recorded_at,
                    "horizon_min": horizon,
                    "model": model,
                    "predicted_return_pct": 100 * pred,
                    "profit_probability_pct": 100 * p,
                    **actual
                }

                if actual["status"] == "EVALUATED":

                    y = actual["actual_return_pct"]

                    row.update({
                        "error_pp": 100 * pred - y,

                        "direction_correct":
                            (pred > 0) == (y > 0),

                        "brier":
                            (p - float(y > 0)) ** 2
                    })

                rows.append(row)

    return pd.DataFrame(rows)


# 3. Model performance metrics

def metrics(frame, by_horizon=False):

    result = []

    keys = (
        ["model", "horizon_min"]
        if by_horizon else "model"
    )

    for key, g in frame.groupby(keys):

        error = g["error_pp"]

        model, horizon = (
            key if by_horizon else (key, "ALL")
        )

        result.append({

            "model": model,

            "horizon": horizon,

            "n": len(g),

            "MAE_pp":
                error.abs().mean(),

            "RMSE_pp":
                math.sqrt((error ** 2).mean()),

            "Bias_pp":
                error.mean(),

            "Direction_accuracy_pct":
                100 * g["direction_correct"].mean(),

            "Brier":
                g["brier"].mean(),

            "Zero_baseline_MAE_pp":
                g["actual_return_pct"].abs().mean()
        })

    return pd.DataFrame(result)


# 4. Streamlit dashboard

def render_prediction_evaluation(blocks):

    import streamlit as st
    import plotly.graph_objects as go

    st.divider()

    st.header("Prediction vs Actual Return")

    st.caption(
        "Read-only evaluation from verified SIP ledger candles. "
        "Hypothetical long trades with V5 fees, slippage and stop-loss. "
        "Not portfolio P&L."
    )

    try:

        frame = evaluate(blocks)

    except (KeyError, ValueError, TypeError) as exc:

        st.error(f"Evaluation unavailable: {exc}")
        return

    if frame.empty:

        st.info("No predictions recorded yet.")
        return

    ensemble = frame[
        frame["model"] == "Ensemble"
    ]

    counts = ensemble["status"].value_counts()

    a, b, c = st.columns(3)

    a.metric(
        "Evaluated horizons",
        int(counts.get("EVALUATED", 0))
    )

    b.metric(
        "Pending horizons",
        int(counts.get("PENDING", 0))
    )

    c.metric(
        "Missing-data horizons",
        int(counts.get("MISSING_DATA", 0))
    )

    done = frame[
        frame["status"] == "EVALUATED"
    ].copy()

    if not done.empty:

        st.subheader("Model diagnostic")

        st.dataframe(
            metrics(done).round(5),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Errors in percentage points. "
            "Bias = predicted minus observed. "
            "Negative bias means underestimation on this sample. "
            "Direction = profitable vs non-profitable. "
            "Lower Brier is better. "
            "The zero baseline predicts a 0% net return."
        )

        st.subheader("Performance by horizon")

        st.dataframe(
            metrics(done, True).round(5),
            use_container_width=True,
            hide_index=True
        )

        if len(done[done["model"] == "Ensemble"]) < 100:

            st.warning(
                "Small sample. Overlapping horizons "
                "are not independent. These metrics "
                "do not establish model profitability."
            )

    horizon = st.selectbox(
        "Evaluation horizon (minutes)",
        [15, 30, 60],
        key="evaluation_horizon"
    )

    subset = frame[
        frame["horizon_min"] == horizon
    ].sort_values("signal_time")

    fig = go.Figure()

    for model in MODELS:

        g = subset[subset["model"] == model]

        fig.add_trace(go.Scatter(
            x=g["signal_time"],
            y=g["predicted_return_pct"],
            mode="lines+markers",
            name=model
        ))

    g = subset[
        (subset["model"] == "Ensemble")
        & (subset["status"] == "EVALUATED")
    ]

    if not g.empty:

        fig.add_trace(go.Scatter(
            x=g["signal_time"],
            y=g["actual_return_pct"],
            mode="lines+markers",
            name="Actual net return",
            line={"dash": "dash", "width": 3}
        ))

    fig.add_hline(
        y=0,
        line_dash="dot"
    )

    fig.update_layout(
        template="plotly_dark",
        height=400,
        yaxis_title="Net return (%)",
        xaxis_title="Signal (UTC)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Evaluation details")

    st.dataframe(
        frame.round(5),
        use_container_width=True,
        hide_index=True
    )
