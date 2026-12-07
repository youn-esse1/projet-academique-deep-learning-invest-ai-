import pandas as pd

CASH = "cash"
ACTIVE = "active_exposure_v1"
DEMO = "demo_threshold"
DELAYED = "delayed_threshold_v1"
RANKED = "ranked_fixed_v1"
RANKED_THRESHOLD = 0.40193854570388793
RANKED_HORIZON = 60
RANKED_INTERVAL = 5


def ranked_config():
    return {
        "policy": RANKED,
        "profit_score_threshold": RANKED_THRESHOLD,
        "horizon_min": RANKED_HORIZON,
        "decision_interval_min": RANKED_INTERVAL,
        "requires_positive_predicted_return": False,
        "calibration_run": "20261202T122537378729Z",
        "calibration_session_count": 40,
        "holdout_run": "20261202T123308474338Z",
        "experimental_only": True
    }


START = "2026-11-30"
END = "2026-12-04"


def resolve_policy(mode, policy=None):

    if mode == "official":
        policy = CASH if policy is None else policy

        if policy not in (CASH, ACTIVE, DELAYED, RANKED):
            raise ValueError("Invalid official policy")

    elif mode == "demo":
        policy = DEMO if policy is None else policy

        if policy != DEMO:
            raise ValueError("Invalid demo policy")

    else:
        raise ValueError("Invalid mode")

    return policy


def is_active_signal(signal):

    from src.agents.prediction_v5_agent import get_market_hours

    signal = pd.Timestamp(signal)

    if signal.tzinfo is None:
        return False

    session = signal.tz_convert("America/New_York").date()

    if not START <= session.isoformat() <= END:
        return False

    market_open, market_close, _ = get_market_hours(session)

    # 14 warm-up bars + 16 ready bars
    first_signal = market_open + pd.Timedelta(minutes=150)

    return (
        signal == first_signal
        and signal + pd.Timedelta(minutes=60) <= market_close
    )


def is_delayed_signal(signal):

    from src.agents.prediction_v5_agent import get_market_hours

    signal = pd.Timestamp(signal)

    if signal.tzinfo is None:
        return False

    signal = signal.tz_convert("UTC")

    if signal != signal.floor("30min"):
        return False

    session = signal.tz_convert("America/New_York").date()

    if not START <= session.isoformat() <= END:
        return False

    opening, closing, _ = get_market_hours(session)

    first = opening + pd.Timedelta(minutes=150)

    return (
        first <= signal
        and signal + pd.Timedelta(minutes=60) <= closing
        and (signal - first) % pd.Timedelta(minutes=30)
            == pd.Timedelta(0)
    )


def is_ranked_signal(signal):
    from src.agents.prediction_v5_agent import get_market_hours

    signal = pd.Timestamp(signal)
    if pd.isna(signal) or signal.tzinfo is None:
        return False
    signal = signal.tz_convert("UTC")
    session = signal.tz_convert("America/New_York").date()
    if not START <= session.isoformat() <= END:
        return False
    opening, closing, _ = get_market_hours(session)
    first = opening + pd.Timedelta(minutes=150)
    return (
        first <= signal
        and signal + pd.Timedelta(minutes=RANKED_HORIZON) <= closing
        and (signal - first) % pd.Timedelta(minutes=RANKED_INTERVAL)
            == pd.Timedelta(0)
    )


def is_policy_signal(policy, signal):
    # Legacy active policy retains its 30-minute observation grid.
    if policy == RANKED:
        return is_ranked_signal(signal)
    return is_delayed_signal(signal)
