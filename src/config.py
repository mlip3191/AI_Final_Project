"""Project paths and constants. docs/PLAN.md §3 explains the choices."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

DEVELOPMENT_CSV = DATA_DIR / "development.csv"
TEST_CSV = SPLITS_DIR / "test.csv"  # LOCKED: only scripts/evaluate_test.py may read it (CLAUDE.md)
TRAINPOOL_CSV = SPLITS_DIR / "trainpool.csv"
FOLDS_CSV = SPLITS_DIR / "folds.csv"
SPLIT_MANIFEST = SPLITS_DIR / "split_manifest.json"

SPLIT_SEED = 42

# Values of the 3-class `label` column; binary_label is 0 only for Human-Written.
LABELS = ["Human-Written", "AI-Written", "Human-and-AI-Written"]

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
