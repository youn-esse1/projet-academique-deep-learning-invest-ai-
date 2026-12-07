"""
Backward-compatible import wrapper.

Canonical implementation:
    src.ml.models_v5
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.models_v5 import (
    CausalConv1d,
    TemporalBlock,
    MultiTaskHeads,
    TCNV5,
    GRUV5,
    test_model,
)

__all__ = [
    "CausalConv1d",
    "TemporalBlock",
    "MultiTaskHeads",
    "TCNV5",
    "GRUV5",
    "test_model",
]
