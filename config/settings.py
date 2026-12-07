"""Project-wide, deliberately simple configuration."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'raw' / 'intel.csv'
SNAPSHOT_DIR = ROOT / 'data' / 'snapshots'
MODEL_PATH = ROOT / 'models' / 'gru_intel.pt'
RESULTS_DIR = ROOT / 'results'

TICKER = 'INTC'
START_DATE = '2000-01-01'
WINDOW_SIZE = 30
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
HIDDEN_SIZE = 32
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001
PATIENCE = 5
SEED = 42

# Demonstration cutoff only. Confirm the official simulation dates with your professor.
# A training run with this cutoff never sees October 5 onward as training data.
DEFAULT_TRAIN_AS_OF = '2026-10-02'
DEFAULT_SIM_START = '2026-10-05'
DEFAULT_SIM_END = '2026-12-01'  # inclusive if Yahoo has already published this session

INITIAL_CAPITAL = 1_000_000.0
MAX_ALLOCATION = 0.50
SIGNAL_THRESHOLD = 0.0005
FEE_BPS = 10.0  # 0.10% per execution
SLIPPAGE_BPS = 5.0  # 0.05% adverse execution price

# V2: fixed stop 5% below weighted average fill price.
STOP_LOSS_PCT = 0.05
