
from pathlib import Path

import numpy as np
import pandas as pd


# 1. Configuration

DATA_FEATURES = Path("data/processed/intel_features_v5.csv")
DATA_1M = Path("data/processed/intel_1m_regular_v5.csv")

OUTPUT = Path("data/processed/intel_profit_labels_v5.csv")

HORIZONS = (15, 30, 60)

FEE = 0.001
SLIPPAGE = 0.0005
STOP_LOSS = 0.015

MINUTE = pd.Timedelta(minutes=1)
TIMEZONE = "America/New_York"

# Preserve the existing V4 test period
HOLDOUT_START = pd.Timestamp("2026-08-07")


# 2. Load data

def load_data():

    features = pd.read_csv(
        DATA_FEATURES,
        dtype={"features_ready": bool}
    )

    for column in ["timestamp", "bar_end"]:

        features[column] = pd.to_datetime(
            features[column],
            utc=True
        )

    features["session"] = pd.to_datetime(
        features["session"]
    )

    features = features.sort_values("timestamp")

    minute_data = pd.read_csv(DATA_1M)

    minute_data["timestamp"] = pd.to_datetime(
        minute_data["timestamp"],
        utc=True
    )

    minute_data = (
        minute_data
        .set_index("timestamp")
        .sort_index()
    )

    assert not features["timestamp"].duplicated().any()
    assert not minute_data.index.has_duplicates

    assert (
        features["bar_end"] - features["timestamp"]
        == 5 * MINUTE
    ).all()

    return features, minute_data


# 3. Simulate one hypothetical long trade

def simulate_trade(opens, lows, closes):

    entry_price = float(opens[0])

    buy_fill = entry_price * (1 + SLIPPAGE)

    stop_price = buy_fill * (1 - STOP_LOSS)

    # Detect the first minute touching the stop
    stop_hits = np.flatnonzero(lows <= stop_price)

    if len(stop_hits) > 0:

        exit_offset = int(stop_hits[0])

        if opens[exit_offset] <= stop_price:

            exit_price = float(opens[exit_offset])
            exit_reason = "STOP_GAP"

        else:

            exit_price = stop_price
            exit_reason = "STOP_LOSS"

    else:

        exit_offset = len(closes) - 1

        exit_price = float(closes[-1])

        exit_reason = "TIME_EXIT"

    # Apply execution costs
    sell_fill = exit_price * (1 - SLIPPAGE)

    entry_cost = buy_fill * (1 + FEE)

    exit_proceeds = sell_fill * (1 - FEE)

    gross_return = exit_price / entry_price - 1

    net_return = exit_proceeds / entry_cost - 1

    return {
        "entry_price": entry_price,
        "exit_price": exit_price,
        "buy_fill": buy_fill,
        "sell_fill": sell_fill,
        "stop_price": stop_price,
        "exit_offset": exit_offset,
        "exit_reason": exit_reason,
        "gross_return": gross_return,
        "net_return": net_return,
        "profitable": int(net_return > 0)
    }


# 4. Build profit-aware labels

def build_labels(features, minute_data):

    rows = []

    minute_sessions = dict(
        tuple(
            minute_data.groupby(
                minute_data.index.tz_convert(TIMEZONE).date
            )
        )
    )

    for session, group in features.groupby("session"):

        group = group.reset_index(drop=True)

        bars = minute_sessions[session.date()]

        market_open = group["timestamp"].iloc[0]

        market_close = group["bar_end"].iloc[-1]

        expected_minutes = pd.date_range(
            start=market_open,
            end=market_close,
            freq="1min",
            inclusive="left"
        )

        assert len(bars) == len(expected_minutes)
        assert (bars.index == expected_minutes).all()

        opens = bars["open"].to_numpy(dtype=float)
        lows = bars["low"].to_numpy(dtype=float)
        closes = bars["close"].to_numpy(dtype=float)

        ready_count = 0

        for i, candle in group.iterrows():

            if not candle["features_ready"]:

                ready_count = 0
                continue

            ready_count += 1

            signal_time = candle["bar_end"]

            # Require all three horizons before market close
            max_exit_time = (
                signal_time + max(HORIZONS) * MINUTE
            )

            if max_exit_time > market_close:
                continue

            entry_time = signal_time + MINUTE

            entry_pos = bars.index.get_loc(entry_time)

            for horizon in HORIZONS:

                planned_exit_time = (
                    signal_time + horizon * MINUTE
                )

                # Horizon measured from decision time.
                # Entry occurs one minute later.
                end_pos = entry_pos + horizon - 1

                result = simulate_trade(
                    opens[entry_pos:end_pos],
                    lows[entry_pos:end_pos],
                    closes[entry_pos:end_pos]
                )

                exit_bar_time = bars.index[
                    entry_pos + result.pop("exit_offset")
                ]

                rows.append({
                    "session": session,
                    "signal_time": signal_time,
                    "entry_time": entry_time,
                    "planned_exit_time": planned_exit_time,
                    "exit_bar_time": exit_bar_time,
                    "exit_observed_at": exit_bar_time + MINUTE,
                    "market_close": market_close,
                    "horizon_min": horizon,
                    "available_history": ready_count,
                    **result
                })

    return pd.DataFrame(rows)


# 5. Unit tests for financial calculations

def test_simulation():

    # Case 1: No price movement => loss after costs

    result = simulate_trade(
        np.array([100.0, 100.0]),
        np.array([100.0, 100.0]),
        np.array([100.0, 100.0])
    )

    assert result["net_return"] < 0
    assert result["profitable"] == 0
    assert result["exit_reason"] == "TIME_EXIT"

    # Case 2: Price increase below trading costs

    result = simulate_trade(
        np.array([100.0, 100.1]),
        np.array([100.0, 100.1]),
        np.array([100.1, 100.2])
    )

    assert result["gross_return"] > 0
    assert result["net_return"] < 0

    # Case 3: Profitable trade

    result = simulate_trade(
        np.array([100.0, 100.5]),
        np.array([100.0, 100.4]),
        np.array([100.5, 101.0])
    )

    assert result["net_return"] > 0
    assert result["profitable"] == 1

    # Case 4: Normal stop-loss

    result = simulate_trade(
        np.array([100.0, 99.0]),
        np.array([99.5, 98.0]),
        np.array([99.8, 98.5])
    )

    assert result["exit_reason"] == "STOP_LOSS"
    assert result["exit_price"] == result["stop_price"]
    assert result["profitable"] == 0

    # Case 5: Price gaps below stop

    result = simulate_trade(
        np.array([100.0, 97.0]),
        np.array([99.5, 96.0]),
        np.array([99.8, 97.5])
    )

    assert result["exit_reason"] == "STOP_GAP"
    assert result["exit_price"] == 97.0
    assert result["net_return"] < -STOP_LOSS

    print("All 5 financial unit tests passed.")


# 6. Verify generated labels

def verify_labels(labels, minute_data):

    assert not labels.empty

    # Temporal consistency

    assert (
        labels["entry_time"] - labels["signal_time"]
        == MINUTE
    ).all()

    assert (
        labels["planned_exit_time"] - labels["signal_time"]
        == pd.to_timedelta(labels["horizon_min"], unit="min")
    ).all()

    assert (
        labels["entry_time"] <= labels["exit_bar_time"]
    ).all()

    assert (
        labels["exit_observed_at"] <= labels["planned_exit_time"]
    ).all()

    assert (
        labels["planned_exit_time"] <= labels["market_close"]
    ).all()

    # Financial consistency

    expected_net = (
        labels["exit_price"] * (1 - SLIPPAGE) * (1 - FEE)
        / (
            labels["entry_price"]
            * (1 + SLIPPAGE)
            * (1 + FEE)
        )
        - 1
    )

    np.testing.assert_allclose(
        labels["net_return"],
        expected_net,
        rtol=1e-10,
        atol=1e-12
    )

    assert np.isfinite(labels["net_return"]).all()

    assert (
        labels["net_return"] < labels["gross_return"]
    ).all()

    assert (
        labels["profitable"]
        == (labels["net_return"] > 0).astype(int)
    ).all()

    # Three unique horizons per decision

    assert not labels.duplicated(
        ["signal_time", "horizon_min"]
    ).any()

    assert set(labels["horizon_min"]) == set(HORIZONS)

    assert (
        labels.groupby("signal_time").size()
        == len(HORIZONS)
    ).all()

    assert (labels["available_history"] > 0).all()

    # Verify all entry prices against original 1m prices

    expected_entries = minute_data["open"].reindex(
        labels["entry_time"]
    ).to_numpy()

    np.testing.assert_allclose(
        labels["entry_price"],
        expected_entries
    )

    # Independent path verification on random samples

    samples = labels.sample(
        n=min(100, len(labels)),
        random_state=42
    )

    for row in samples.itertuples():

        path = minute_data.loc[
            row.entry_time:
            row.planned_exit_time - MINUTE
        ]

        assert len(path) == row.horizon_min - 1

        for timestamp, bar in path.iterrows():

            if bar["low"] <= row.stop_price:

                expected_exit = min(
                    bar["open"],
                    row.stop_price
                )

                expected_time = timestamp

                break

        else:

            expected_exit = path["close"].iloc[-1]

            expected_time = path.index[-1]

        assert np.isclose(
            row.exit_price,
            expected_exit
        )

        assert row.exit_bar_time == expected_time

    print("All label verification tests passed.")


# 7. Display statistics

def display_statistics(labels):

    print("\n========== V5 LABEL REPORT ==========")

    print("Total labels:", len(labels))

    print(
        "Unique decision times:",
        labels["signal_time"].nunique()
    )

    print(
        "Trading sessions:",
        labels["session"].nunique()
    )

    print(
        "Missing values:",
        labels.isna().sum().sum()
    )

    print("\n========== WINDOW SIZE AVAILABILITY ==========")

    for window in [12, 16, 24, 32, 48]:

        subset = labels[
            labels["available_history"] >= window
        ]

        print(
            f"Window {window}: "
            f"{subset['signal_time'].nunique()} decisions"
        )

    # Development period only:
    # Do not inspect holdout profitability statistics

    development = labels[
        (labels["session"] < HOLDOUT_START)
        & (labels["available_history"] >= 24)
    ]

    print("\n========== DEVELOPMENT STATISTICS ==========")

    print("Window size: 24")
    print("Holdout excluded from statistics.")

    for horizon, group in development.groupby("horizon_min"):

        print(f"\n--- Horizon: {horizon} minutes ---")

        print("Samples:", len(group))

        print(
            "Profitable ratio:",
            f"{group['profitable'].mean():.2%}"
        )

        print(
            "Mean gross return:",
            f"{group['gross_return'].mean():.4%}"
        )

        print(
            "Mean net return:",
            f"{group['net_return'].mean():.4%}"
        )

        print(
            "Median net return:",
            f"{group['net_return'].median():.4%}"
        )

        print("\nExit reasons:")

        print(group["exit_reason"].value_counts())


# 8. Main

if __name__ == "__main__":

    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} already exists")

    test_simulation()

    features, minute_data = load_data()

    labels = build_labels(
        features,
        minute_data
    )

    verify_labels(
        labels,
        minute_data
    )

    display_statistics(labels)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    labels.to_csv(
        OUTPUT,
        index=False,
        mode="x"
    )

    print(f"\nDataset saved to: {OUTPUT}")
