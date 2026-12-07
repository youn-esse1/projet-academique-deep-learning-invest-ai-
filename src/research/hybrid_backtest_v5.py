import argparse
import json
import math

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


CAPITAL = 1_000_000.0

FEE = 0.001
SLIP = 0.0005
STOP = 0.015

ALLOCATION = 0.20
RISK = 0.005
DAILY_LOSS = 0.02
DRAWDOWN = 0.10

HORIZON = 30
DEV_END = "2026-08-06"

MODEL = Path(
    "results/experiments/v5/final_models/"
    "20261127T040641047972Z"
)

POLICIES = (
    "CASH",
    "DL",
    "TECHNICAL",
    "HYBRID"
)

M = pd.Timedelta(minutes=1)


# ==========================================
# 1. TECHNICAL INDICATORS
# ==========================================

def technical(minutes):

    g = minutes.resample(
        "5min",
        closed="left",
        label="right"
    )

    close = g["close"].last()
    vol = g["volume"].sum()

    dollar = (
        minutes["vwap"].fillna(0)
        * minutes["volume"]
    ).resample(
        "5min",
        closed="left",
        label="right"
    ).sum()

    vwap = dollar.cumsum() / vol.cumsum()

    ema9 = close.ewm(
        span=9,
        adjust=False,
        min_periods=9
    ).mean()

    ema21 = close.ewm(
        span=21,
        adjust=False,
        min_periods=21
    ).mean()

    d = close.diff()

    gain = d.clip(lower=0).rolling(14).mean()

    loss = (-d.clip(upper=0)).rolling(14).mean()

    rsi = 100 - 100 / (1 + gain / loss)

    rsi = rsi.mask(
        (gain == 0) & (loss == 0),
        50
    )

    momentum = close.pct_change(6)

    f = pd.DataFrame(dict(
        close=close,
        ema9=ema9,
        ema21=ema21,
        rsi=rsi,
        momentum=momentum,
        vwap=vwap
    ))

    f["technical"] = (
        (ema9 > ema21)
        & rsi.between(50, 70)
        & (momentum > 0)
        & (close > vwap)
    )

    return f


# ==========================================
# 2. STRATEGY POLICIES
# ==========================================

def decision(policy, s):

    if policy == "CASH":
        return False

    if policy == "DL":
        return s["r"] > 0 and s["p"] >= 0.40

    if policy == "TECHNICAL":
        return bool(s["technical"])

    if policy == "HYBRID":
        return (
            bool(s["technical"])
            and s["r"] >= -0.003
            and s["p"] >= 0.25
        )

    raise ValueError(policy)


# ==========================================
# 3. SIMULATED EXECUTION AND RISK
# ==========================================

def net_sell(raw):

    return raw * (1 - SLIP) * (1 - FEE)


def simulate(sessions, policy, decision_fn=decision):

    cash = peak = CAPITAL

    max_dd = 0.0

    trades = []
    days = []

    rejected = 0

    def mark(value):

        nonlocal peak, max_dd

        peak = max(peak, value)

        max_dd = max(
            max_dd,
            1 - value / peak
        )

    for session, bars, signals in sessions:

        day_start = cash

        pos = pending = None

        def equity(price):

            return cash + (
                pos["quantity"] * net_sell(price)
                if pos else 0
            )

        def sell(t, price, reason):

            nonlocal cash, pos

            proceeds = (
                pos["quantity"] * net_sell(price)
            )

            cash += proceeds

            trades.append(dict(
                policy=policy,
                session=session,
                **pos,
                exit_time=t,
                raw_exit=price,
                reason=reason,
                pnl=proceeds - pos["cost"],
                net_return=proceeds / pos["cost"] - 1
            ))

            pos = None

            mark(cash)

        for t, b in zip(
            bars.index,
            bars.itertuples(index=False)
        ):

            # Opening price: gap stop

            if pos and b.open <= pos["stop"]:

                sell(t, b.open, "STOP_GAP")

            mark(equity(b.open))

            # Execute a pending BUY

            if pending and pending["entry_time"] == t:

                s = pending
                pending = None

                if (
                    pos
                    or cash <= day_start * (1 - DAILY_LOSS)
                    or cash <= peak * (1 - DRAWDOWN)
                ):

                    rejected += 1

                else:

                    buy = b.open * (1 + SLIP)

                    cost = buy * (1 + FEE)

                    stop = buy * (1 - STOP)

                    loss = cost - net_sell(stop)

                    q = min(
                        math.floor(cash * ALLOCATION / cost),
                        math.floor(cash * RISK / loss),
                        math.floor(cash / cost)
                    )

                    if q > 0:

                        pos = dict(
                            **s,
                            quantity=q,
                            raw_entry=b.open,
                            cost=q * cost,
                            stop=stop
                        )

                        cash -= pos["cost"]

                        mark(equity(b.open))

                    else:

                        rejected += 1

            # Completed minute: stop before time exit

            if pos and b.low <= pos["stop"]:

                sell(t + M, pos["stop"], "STOP_LOSS")

            elif pos and t + M == pos["exit_deadline"]:

                sell(t + M, b.close, "TIME_EXIT")

            mark(equity(b.close))

            # Generate a decision at minute close

            signal = t + M

            if signal in signals and not pos and not pending:

                s = signals[signal]

                if decision_fn(policy, s):

                    pending = dict(
                        signal_time=signal,
                        entry_time=signal + M,
                        exit_deadline=signal + HORIZON * M,
                        predicted_net_return=s["r"],
                        profit_probability=s["p"]
                    )

        if pos or pending:

            raise RuntimeError(
                f"Unclosed order/position: {session}"
            )

        days.append(dict(
            policy=policy,
            session=session,
            equity=cash,
            daily_return=cash / day_start - 1
        ))

    dr = pd.Series(
        [d["daily_return"] for d in days],
        dtype=float
    )

    std = dr.std(ddof=1)

    sharpe = (
        float(np.sqrt(252) * dr.mean() / std)
        if np.isfinite(std) and std > 0
        else None
    )

    summary = dict(
        policy=policy,
        sessions=len(days),
        closed_trades=len(trades),
        risk_rejections=rejected,
        final_equity=cash,
        net_pnl=cash - CAPITAL,
        return_pct=100 * (cash / CAPITAL - 1),
        max_drawdown_pct=100 * max_dd,
        sharpe_daily_annualized=sharpe,
        win_rate_pct=(
            100 * sum(t["pnl"] > 0 for t in trades)
            / len(trades)
            if trades else None
        )
    )

    return summary, trades, days


# ==========================================
# 4. SYNTHETIC SELF TEST
# ==========================================

def self_test():

    t = pd.Timestamp("2026-01-05T14:30Z")

    idx = pd.date_range(
        t,
        periods=90,
        freq="min"
    )

    frame = pd.DataFrame(dict(
        open=50.0,
        high=50.1,
        low=49.9,
        close=50.0,
        volume=1000.0,
        vwap=50.0
    ), index=idx)

    sig = t + 5 * M

    s = {
        sig: dict(r=0.005, p=0.6, technical=True)
    }

    assert simulate(
        [("fixture", frame, s)], "CASH"
    )[0]["final_equity"] == CAPITAL

    for p in POLICIES[1:]:

        a, tr, _ = simulate(
            [("fixture", frame, s)], p
        )

        assert len(tr) == 1
        assert tr[0]["reason"] == "TIME_EXIT"
        assert tr[0]["entry_time"] == sig + M
        assert tr[0]["exit_time"] == sig + HORIZON * M

        expected = (
            net_sell(50)
            / (50 * (1 + SLIP) * (1 + FEE))
            - 1
        )

        assert abs(
            tr[0]["net_return"] - expected
        ) < 1e-12

        assert a["net_pnl"] < 0

    f = frame.copy()

    f.loc[
        sig + 2 * M,
        ["open", "low", "close"]
    ] = 48.0

    assert simulate(
        [("fixture", f, s)], "HYBRID"
    )[1][0]["reason"] == "STOP_GAP"

    f = frame.copy()

    f.loc[sig + 2 * M, "low"] = 48.0

    assert simulate(
        [("fixture", f, s)], "HYBRID"
    )[1][0]["reason"] == "STOP_LOSS"

    assert not decision(
        "DL",
        dict(r=-0.002, p=0.3, technical=True)
    )

    assert decision(
        "HYBRID",
        dict(r=-0.002, p=0.3, technical=True)
    )

    # Future prices must not change past indicators.

    f = frame.copy()

    f.loc[idx[30]:, "close"] = 55.0

    pd.testing.assert_frame_equal(
        technical(frame).loc[:idx[30]],
        technical(f).loc[:idx[30]]
    )

    print("HYBRID BACKTEST SELF TEST: PASSED")


# ==========================================
# 5. HISTORICAL DATA AND MODEL INFERENCE
# ==========================================

def main():

    global HORIZON

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--self-test",
        action="store_true"
    )

    ap.add_argument(
        "--horizon",
        type=int,
        choices=[15, 30, 60],
        default=30
    )

    ap.add_argument(
        "--interval",
        type=int,
        choices=[5, 30],
        default=30
    )

    args = ap.parse_args()

    HORIZON = args.horizon

    print("Backtest horizon:", HORIZON, "minutes")

    if args.self_test:

        self_test()

        return

    from src.agents.prediction_v5_agent import (
        PredictionV5Agent,
        get_market_hours
    )

    import pandas_market_calendars as mcal

    self_test()

    features = pd.read_csv(
        "data/processed/intel_features_v5.csv"
    )

    features["session"] = pd.to_datetime(
        features["session"]
    ).dt.strftime("%Y-%m-%d")

    features["bar_end"] = pd.to_datetime(
        features["bar_end"], utc=True
    )

    features = features.loc[
        features["session"] <= DEV_END
    ].copy()

    dates = sorted(
        features["session"].unique()
    )[-60:]

    if len(dates) != 60 or dates[-1] != DEV_END:

        raise RuntimeError(
            "Expected 60 development sessions"
        )

    schedule = mcal.get_calendar("NASDAQ").schedule(
        start_date=dates[0],
        end_date=DEV_END
    )

    if list(
        schedule.index.strftime("%Y-%m-%d")
    ) != dates:

        raise RuntimeError("Development calendar mismatch")

    raw_path = Path(
        "data/processed/intel_1m_regular_v5.csv"
    )

    available = pd.read_csv(
        raw_path,
        nrows=0
    ).columns

    required = [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]

    if "vwap" in available:

        required.append("vwap")

    raw = pd.read_csv(
        raw_path,
        usecols=required
    )

    if "vwap" not in raw.columns:

        raw["vwap"] = (
            raw["high"]
            + raw["low"]
            + raw["close"]
        ) / 3.0

        vwap_source = "HLC3_VOLUME_WEIGHTED_PROXY"

        print("VWAP: using typical price approximation")

    else:

        vwap_source = "CSV_VWAP"

        print("VWAP: using original column")

    raw["timestamp"] = pd.to_datetime(
        raw["timestamp"], utc=True
    )

    raw["session"] = raw["timestamp"].dt.tz_convert(
        "America/New_York"
    ).dt.strftime("%Y-%m-%d")

    raw = raw.loc[raw["session"].isin(dates)]

    predictor = PredictionV5Agent(MODEL)

    predictor.model_run_id = MODEL.name

    sessions = []

    signal_rows = []

    for day in dates:

        opening, closing, _ = get_market_hours(
            pd.Timestamp(day).date()
        )

        bars = raw.loc[
            raw["session"] == day
        ].drop(
            columns="session"
        ).set_index(
            "timestamp"
        ).sort_index()

        expected = pd.date_range(
            opening,
            closing - M,
            freq="min"
        )

        if not bars.index.equals(expected):

            raise RuntimeError(
                f"Missing or duplicate SIP minutes: {day}"
            )

        prices = bars[
            ["open", "high", "low", "close"]
        ]

        if (
            not np.isfinite(prices.to_numpy()).all()
            or (prices <= 0).any().any()
            or (
                bars.low
                > prices[["open", "close"]].min(axis=1)
            ).any()
            or (
                bars.high
                < prices[["open", "close"]].max(axis=1)
            ).any()
            or not np.isfinite(bars.volume).all()
            or (bars.volume < 0).any()
            or not np.isfinite(
                bars.loc[bars.volume > 0, "vwap"]
            ).all()
            or (
                bars.loc[bars.volume > 0, "vwap"] <= 0
            ).any()
        ):

            raise RuntimeError(
                f"Invalid SIP candle: {day}"
            )

        tech = technical(bars)

        f = features.loc[
            features["session"] == day
        ].sort_values("bar_end")

        signals = {}

        for t in pd.date_range(
            opening + 150 * M,
            closing - 60 * M,
            freq=f"{args.interval}min"
        ):

            result = predictor.predict(
                f.loc[f["bar_end"] <= t],
                t
            )["predictions"][str(HORIZON)]

            v = tech.loc[t]

            if not np.isfinite(
                v[
                    ["close", "ema9", "ema21",
                     "rsi", "momentum", "vwap"]
                ].astype(float)
            ).all():

                raise RuntimeError(
                    f"Invalid indicators: {t}"
                )

            s = dict(
                r=float(result["predicted_net_return"]),
                p=float(result["profit_probability"]),
                technical=bool(v.technical)
            )

            if (
                not math.isfinite(s["r"])
                or not 0 <= s["p"] <= 1
            ):

                raise RuntimeError(
                    f"Invalid forecast: {t}"
                )

            signals[t] = s

            signal_rows.append(dict(
                session=day,
                signal_time=t,
                **s,
                **{
                    p: decision(p, s)
                    for p in POLICIES
                }
            ))

        sessions.append((day, bars, signals))

        print(
            day,
            "signals:",
            len(signals),
            flush=True
        )

    # ======================================
    # 6. COMPARE ALL FOUR POLICIES
    # ======================================

    summary = []
    trades = []
    daily = []

    for p in POLICIES:

        a, b, c = simulate(sessions, p)

        summary.append(a)
        trades.extend(b)
        daily.extend(c)

    out = Path(
        "results/experiments/v5/hybrid_strategy"
    ) / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    out.mkdir(parents=True, exist_ok=False)

    pd.DataFrame(summary).to_csv(
        out / "summary.csv", index=False
    )

    pd.DataFrame(
        trades,
        columns=[
            "policy", "session", "signal_time",
            "entry_time", "exit_deadline",
            "predicted_net_return", "profit_probability",
            "quantity", "raw_entry", "cost", "stop",
            "exit_time", "raw_exit", "reason",
            "pnl", "net_return"
        ]
    ).to_csv(
        out / "trades.csv", index=False
    )

    pd.DataFrame(daily).to_csv(
        out / "daily_equity.csv", index=False
    )

    pd.DataFrame(signal_rows).to_csv(
        out / "signals.csv", index=False
    )

    config = dict(
        scope="EXPLORATORY_DEVELOPMENT_NOT_OOS",
        model_run_id=MODEL.name,
        start=dates[0],
        end=dates[-1],
        horizon_min=HORIZON,
        decision_interval_min=args.interval,
        initial_capital=CAPITAL,
        fee=FEE,
        slippage=SLIP,
        stop=STOP,
        allocation=ALLOCATION,
        risk=RISK,
        daily_loss=DAILY_LOSS,
        drawdown=DRAWDOWN,
        vwap_source=vwap_source,
        hybrid_p=0.25,
        hybrid_r=-0.003,
        dl_p=0.40
    )

    (out / "config.json").write_text(
        json.dumps(config, indent=2)
    )

    print(
        "\nDEVELOPMENT EXPLORATORY ONLY - NOT OUT-OF-SAMPLE"
    )

    print(
        pd.DataFrame(summary).round(5).to_string(index=False)
    )

    print(
        pd.DataFrame(signal_rows)[
            list(POLICIES)
        ].sum().to_string()
    )

    print("Saved:", out)

    print("HYBRID BACKTEST: PASSED")


if __name__ == "__main__":
    main()
