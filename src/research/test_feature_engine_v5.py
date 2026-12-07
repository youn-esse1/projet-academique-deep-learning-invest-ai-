
import numpy as np
import pandas as pd

from src.ingestion.feature_engine import FeatureEngine


INTRADAY = Path = (
    "data/processed/intel_5m_regular_v5.csv"
)

DAILY = (
    "data/raw/intel_daily_yahoo_v5.csv"
)

REFERENCE = (
    "data/processed/intel_features_v5.csv"
)


if __name__ == "__main__":

    engine = FeatureEngine()

    # 1. Load historical data

    intraday = pd.read_csv(INTRADAY)

    daily = pd.read_csv(DAILY)

    reference = pd.read_csv(REFERENCE)

    print("========== FEATURE ENGINE TEST ==========")

    print("Intraday candles:", len(intraday))

    print("Daily candles:", len(daily))

    print("Reference rows:", len(reference))

    # 2. Generate all 19 features

    result = engine.build_history(
        intraday,
        daily
    )

    assert len(result) == len(reference)

    assert result["timestamp"].is_monotonic_increasing

    assert not result["timestamp"].duplicated().any()

    print("\nDataset dimensions: PASSED")

    # 3. Compare timestamps

    actual_timestamps = pd.to_datetime(
        result["timestamp"],
        utc=True
    )

    expected_timestamps = pd.to_datetime(
        reference["timestamp"],
        utc=True
    )

    np.testing.assert_array_equal(
        actual_timestamps.to_numpy(),
        expected_timestamps.to_numpy()
    )

    print("Timestamp alignment: PASSED")

    # 4. Compare daily source dates

    actual_sources = pd.to_datetime(
        result["daily_source_date"]
    )

    expected_sources = pd.to_datetime(
        reference["daily_source_date"]
    )

    np.testing.assert_array_equal(
        actual_sources.to_numpy(),
        expected_sources.to_numpy()
    )

    print("Daily source alignment: PASSED")

    # 5. Compare all 19 features

    print("\n========== FEATURE COMPARISON ==========")

    for feature in engine.feature_names:

        actual = result[feature].to_numpy(
            dtype=float
        )

        expected = reference[feature].to_numpy(
            dtype=float
        )

        difference = np.abs(
            actual - expected
        )

        max_difference = np.nanmax(
            difference
        )

        print(
            f"{feature}: Max difference = "
            f"{max_difference:.15g}"
        )

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-9,
            atol=1e-12,
            equal_nan=True
        )

    print("\nAll 19 features match.")

    # 6. Compare readiness

    actual_ready = result[
        "features_ready"
    ].astype(bool).to_numpy()

    expected_ready = reference[
        "features_ready"
    ].astype(bool).to_numpy()

    np.testing.assert_array_equal(
        actual_ready,
        expected_ready
    )

    print("Feature readiness: PASSED")

    # 7. Test latest model window

    latest = engine.latest_ready_window(
        result,
        window_size=16
    )

    assert latest.shape == (16, 19)

    assert np.isfinite(latest).all()

    print("\n========== MODEL INPUT ==========")

    print("TCN input:", latest.shape)

    print("GRU input:", latest[-12:].shape)

    print("Model input validation: PASSED")

    # 8. Test live partial-session processing

    session_bars = intraday.copy()

    session_bars["timestamp"] = pd.to_datetime(
        session_bars["timestamp"],
        utc=True
    )

    local_dates = (
        session_bars["timestamp"]
        .dt.tz_convert("America/New_York")
        .dt.strftime("%Y-%m-%d")
    )

    session_bars = session_bars.loc[
        local_dates == "2026-11-25"
    ]

    partial_as_of = pd.Timestamp(
        "2026-11-25T20:59:59Z"
    )

    partial = engine.build_session(
        session_bars,
        daily,
        as_of=partial_as_of
    )

    assert (
        partial["timestamp"].max()
        == pd.Timestamp("2026-11-25T20:50:00Z")
    )

    assert len(partial) == 77

    print("Incomplete 5m candle exclusion: PASSED")

    # 9. Verify partial output matches the historical reference

    reference_day = result.loc[
        result["session"].astype(str).str.startswith(
            "2026-11-25"
        )
    ]

    comparison = partial[
        engine.feature_names
    ].to_numpy(dtype=float)

    expected = reference_day.iloc[:77][
        engine.feature_names
    ].to_numpy(dtype=float)

    np.testing.assert_allclose(
        comparison,
        expected,
        rtol=1e-9,
        atol=1e-12,
        equal_nan=True
    )

    print("Partial-session causality: PASSED")

    print("\nAll FeatureEngine tests passed.")

    print("No historical dataset was modified.")
