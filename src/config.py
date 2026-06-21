from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

LOOKBACK_DAYS = 21
TRADING_DAYS = 252
DEFAULT_TEST_SIZE = 0.2
RANDOM_SEED = 42
