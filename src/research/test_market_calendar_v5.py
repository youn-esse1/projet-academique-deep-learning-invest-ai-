
import pandas as pd

from src.ingestion.market_calendar import MarketCalendar


if __name__ == "__main__":

    calendar = MarketCalendar()

    # TEST 1: Normal session

    normal = calendar.expected_minutes(
        "2026-11-25"
    )

    assert len(normal) == 390

    print("Normal session calendar: PASSED")

    # TEST 2: Early close

    early = calendar.expected_minutes(
        "2025-11-28"
    )

    assert len(early) == 210

    print("Early-close calendar: PASSED")

    # TEST 3: Holiday

    holiday = calendar.expected_minutes(
        "2026-11-26"
    )

    assert len(holiday) == 0

    print("Holiday detection: PASSED")

    # TEST 4: Premarket and after-hours

    bars = pd.DataFrame({

        "timestamp": pd.to_datetime([

            "2026-11-25T14:29:00Z",
            "2026-11-25T14:30:00Z",
            "2026-11-25T20:59:00Z",
            "2026-11-25T21:00:00Z"

        ], utc=True),

        "close": [50.0, 50.1, 50.2, 50.3]
    })

    filtered, removed = calendar.filter_regular_minutes(

        bars,

        as_of="2026-11-25T21:00:00Z"
    )

    assert len(filtered) == 2

    assert removed == 2

    assert filtered["timestamp"].iloc[0] == pd.Timestamp(
        "2026-11-25T14:30:00Z"
    )

    assert filtered["timestamp"].iloc[1] == pd.Timestamp(
        "2026-11-25T20:59:00Z"
    )

    print("Regular-hours filtering: PASSED")

    # TEST 5: Incomplete 1m candle

    bars = pd.DataFrame({

        "timestamp": pd.to_datetime([
            "2026-11-25T14:34:00Z"
        ], utc=True),

        "close": [50.0]
    })

    incomplete, _ = calendar.filter_regular_minutes(

        bars,

        as_of="2026-11-25T14:34:59Z"
    )

    assert incomplete.empty

    complete, _ = calendar.filter_regular_minutes(

        bars,

        as_of="2026-11-25T14:35:00Z"
    )

    assert len(complete) == 1

    print("Incomplete candle protection: PASSED")

    # TEST 6: Early-close final minute

    last_early = pd.DataFrame({

        "timestamp": pd.to_datetime([
            "2025-11-28T17:59:00Z",
            "2025-11-28T18:00:00Z"
        ], utc=True),

        "close": [50.0, 50.1]
    })

    filtered, _ = calendar.filter_regular_minutes(

        last_early,

        as_of="2025-11-28T18:00:00Z"
    )

    assert len(filtered) == 1

    assert filtered["timestamp"].iloc[0] == pd.Timestamp(
        "2025-11-28T17:59:00Z"
    )

    print("Early-close final candle: PASSED")

    print("\nAll MarketCalendar tests passed.")
