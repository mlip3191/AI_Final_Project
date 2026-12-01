"""Append-only experiment log at results/experiments.csv. Columns follow CLAUDE.md."""
import csv
import subprocess

from src import config

LOG_PATH = config.RESULTS_DIR / "experiments.csv"

COLUMNS = [
    "run_id", "date", "git_commit", "approach", "base_model", "base_revision", "config", "seed",
    "gpu", "peak_mem_gib", "train_minutes", "split_scheme", "auc", "balanced_accuracy", "macro_f1", "notes",
]


CODE_PATHS = ["predict.py", "src", "scripts", "configs"]


def git_commit() -> str:
    """Short HEAD hash, with -dirty if a tracked file outside results/ is modified or a code folder has new files.

    Untracked files elsewhere, such as caches libraries write into the working directory, can't change what ran,
    so they don't count.
    """
    def git(*args):
        return subprocess.run(["git", *args], cwd=config.REPO_ROOT, capture_output=True, text=True).stdout.strip()

    sha = git("rev-parse", "--short", "HEAD") or "unknown"
    dirty = (git("status", "--porcelain", "--untracked-files=no", "--", ".", ":!results")
             or git("status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS))
    return sha + ("-dirty" if dirty else "")


def append_experiment(row: dict) -> None:
    unknown = set(row) - set(COLUMNS)
    if unknown:
        raise ValueError(f"Unknown experiment columns: {sorted(unknown)}")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in COLUMNS})
