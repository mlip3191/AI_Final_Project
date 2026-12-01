"""Loading the essay CSVs and simple text features."""
import hashlib
import json

import pandas as pd

from src import config


def read_essays(path_or_buffer) -> pd.DataFrame:
    """Read an essay CSV with ids kept as strings and empty fields kept as ''."""
    return pd.read_csv(path_or_buffer, dtype={"essay_id": str, "prompt_id": str}, keep_default_na=False)


def md5(path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def load_trainpool() -> pd.DataFrame:
    """The train pool joined with its fold assignments, after checking both files match split_manifest.json."""
    manifest = json.loads(config.SPLIT_MANIFEST.read_text())
    for path in (config.TRAINPOOL_CSV, config.FOLDS_CSV):
        if md5(path) != manifest["md5"][path.name]:
            raise RuntimeError(f"{path} does not match split_manifest.json; the splits are locked and must not change.")
    pool = read_essays(config.TRAINPOOL_CSV)
    folds = read_essays(config.FOLDS_CSV)
    return pool.merge(folds, on="essay_id", how="left", validate="one_to_one")


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def word_count(text: str) -> int:
    return len(text.split())


def line_break_count(text: str) -> int:
    return normalize_newlines(text).count("\n")
