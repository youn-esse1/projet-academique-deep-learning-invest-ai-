
import numpy as np
import pandas as pd

from src.ingestion.daily_context import DailyContextEngine


DAILY = (
    "data/raw/intel_daily_yahoo_v5.csv"
)

INTRADAY = (
    "data/processed/intel_5m_regular_v5.csv"
)

REFERENCE = (
    "data/processed/intel_5m_daily_context_v5.csv"
)


if __name__ == "__main__":

    engine = DailyContextEngine()

    # 1. Load historical datasets

    daily = pd.read_csv(DAILY)

    intraday = pd.read_csv(INTRADAY)

    reference = pd.read_csv(REFERENCE)

    print("========== DAILY CONTEXT TEST ==========")

    print("Daily candles:", len(daily))
    print("Intraday candles:", len(intraday))
    print("Reference candles:", len(reference))

    # 2. Generate new daily context

    result = engine.attach_daily_context(
        intraday,
        daily
    )

    # 3. Verify dimensions

    assert len(result) == len(reference)

    assert len(engine.FEATURES) == 7

    print("\nDataset dimensions: PASSED")

    # 4. Verify timestamps

    result_timestamps = pd.to_datetime(
        result["timestamp"],
        utc=True
    )

    reference_timestamps = pd.to_datetime(
        reference["timestamp"],
        utc=True
    )

    np.testing.assert_array_equal(
        result_timestamps.to_numpy(),
        reference_timestamps.to_numpy()
    )

    print("Intraday timestamp alignment: PASSED")

    # 5. Verify previous-session dates

    result_sources = pd.to_datetime(
        result["daily_source_date"]
    )

    reference_sources = pd.to_datetime(
        reference["daily_source_date"]
    )

    np.testing.assert_array_equal(
        result_sources.to_numpy(),
        reference_sources.to_numpy()
    )

    print("Daily source date alignment: PASSED")

    # 6. Compare all seven daily features

    print("\n========== FEATURE COMPARISON ==========")

    for feature in engine.FEATURES:

        actual = result[feature].to_numpy(
            dtype=float
        )

        expected = reference[feature].to_numpy(
            dtype=float
        )

        difference = np.abs(
            actual - expected
        )

        max_difference = difference.max()

        print(
            f"{feature}: Max difference = "
            f"{max_difference:.15g}"
        )

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-9,
            atol=1e-12
        )

    print("\nAll seven daily features match.")

    # 7. Verify the final observation

    last = result.iloc[-1]

    assert (
        last["daily_source_date"]
        < last["session"]
    )

    print("\n========== LAST OBSERVATION ==========")

    print(
        result[
            [
                "timestamp",
                "session",
                "daily_source_date"
            ] + engine.FEATURES
        ].tail(1).to_string(index=False)
    )

    print("\nAll DailyContextEngine tests passed.")

    print("Historical reference was not modified.")
