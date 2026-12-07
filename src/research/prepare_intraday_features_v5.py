"""
Backward-compatible wrapper.

Canonical implementation:
    src.ingestion.intraday_features_v5
"""

from src.ingestion.intraday_features_v5 import (
    DATA,
    OUTPUT,
    INTRADAY_FEATURES,
    DAILY_FEATURES,
    FEATURES,
    load_data,
    build_session_features,
    build_features,
    verify_features,
    main,
)

__all__ = [
    "DATA",
    "OUTPUT",
    "INTRADAY_FEATURES",
    "DAILY_FEATURES",
    "FEATURES",
    "load_data",
    "build_session_features",
    "build_features",
    "verify_features",
    "main",
]


if __name__ == "__main__":
    main()
