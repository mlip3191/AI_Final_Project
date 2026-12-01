"""Create the locked train-pool / test split (docs/PLAN.md §3 and Phase 1).

Test set: one whole writing prompt chosen with the seed (test_slice="unseen_prompt") plus 12% of the
other prompts, stratified by prompt_id x label (test_slice="seen_prompt"). Everything else is the
train pool, which gets 5-fold CV, leave-one-prompt-out, and an 80/20 screening split in folds.csv.

The split is made once. If split_manifest.json exists, this script only regenerates the split in memory
and checks it matches the manifest and the files on disk; it never overwrites them without --force.
"""
import argparse
import hashlib
import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.data import md5, read_essays  # noqa: E402

SEEN_PROMPT_TEST_FRACTION = 0.12
SCREEN_VAL_FRACTION = 0.20
N_FOLDS = 5


def strata(df: pd.DataFrame) -> pd.Series:
    return df["prompt_id"] + "|" + df["label"]


def build_splits(dev: pd.DataFrame):
    seed = config.SPLIT_SEED
    prompts = sorted(dev["prompt_id"].unique(), key=int)
    held_out = str(np.random.default_rng(seed).choice(prompts))

    unseen = dev[dev["prompt_id"] == held_out]
    rest = dev[dev["prompt_id"] != held_out]
    pool, seen = train_test_split(rest, test_size=SEEN_PROMPT_TEST_FRACTION, stratify=strata(rest), random_state=seed)

    test = pd.concat([unseen.assign(test_slice="unseen_prompt"), seen.assign(test_slice="seen_prompt")]).sort_index()
    pool = pool.sort_index()

    pool_strata = strata(pool)
    cv_fold = np.empty(len(pool), dtype=int)
    with warnings.catch_warnings():
        # Some prompt x label strata have fewer than 5 essays; StratifiedKFold warns and spreads them as evenly as it can.
        warnings.filterwarnings("ignore", message="The least populated class")
        splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for k, (_, val_idx) in enumerate(splitter.split(pool, pool_strata)):
            cv_fold[val_idx] = k
    _, screen_val_idx = train_test_split(
        np.arange(len(pool)), test_size=SCREEN_VAL_FRACTION, stratify=pool_strata, random_state=seed
    )
    screen_split = np.full(len(pool), "train", dtype=object)
    screen_split[screen_val_idx] = "val"

    folds = pd.DataFrame({
        "essay_id": pool["essay_id"].values,
        "cv_fold": cv_fold,
        "lopo_group": pool["prompt_id"].values,
        "screen_split": screen_split,
    })
    return held_out, test, pool, folds


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


def check_splits(dev, test, pool, folds, outputs) -> None:
    test_ids, pool_ids = set(test["essay_id"]), set(pool["essay_id"])
    assert dev["essay_id"].is_unique, "duplicate essay_id in development.csv"
    assert not test_ids & pool_ids, "essay_id overlap between test and trainpool"
    assert test_ids | pool_ids == set(dev["essay_id"]), "test + trainpool do not cover development.csv"
    assert list(folds["essay_id"]) == list(pool["essay_id"]), "folds.csv rows do not match trainpool"
    # Written files must round-trip to exactly the original rows (essays keep their \r\n line endings).
    written = pd.concat([
        read_essays(io.BytesIO(outputs[config.TEST_CSV])).drop(columns="test_slice"),
        read_essays(io.BytesIO(outputs[config.TRAINPOOL_CSV])),
    ])
    expected = dev.set_index("essay_id").loc[written["essay_id"]].reset_index()
    pd.testing.assert_frame_equal(written.reset_index(drop=True), expected)


def print_counts(test, pool, folds) -> None:
    def table(df, by):
        counts = pd.crosstab(df[by], df["label"]).reindex(columns=config.LABELS, fill_value=0)
        counts["total"] = counts.sum(axis=1)
        return counts.to_string()

    print("\nTest set by slice:\n" + table(test, "test_slice"))
    print("\nTrain pool by prompt:\n" + table(pool, "prompt_id"))
    pool_folds = pool.merge(folds, on="essay_id")
    print("\nTrain pool by 5-fold CV fold:\n" + table(pool_folds, "cv_fold"))
    print("\nTrain pool by screening split:\n" + table(pool_folds, "screen_split"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="overwrite existing split files (breaks the lock)")
    args = parser.parse_args()

    dev = read_essays(config.DEVELOPMENT_CSV)
    held_out, test, pool, folds = build_splits(dev)
    outputs = {config.TEST_CSV: csv_bytes(test), config.TRAINPOOL_CSV: csv_bytes(pool), config.FOLDS_CSV: csv_bytes(folds)}
    check_splits(dev, test, pool, folds, outputs)

    manifest = {
        "seed": config.SPLIT_SEED,
        "held_out_prompt_id": held_out,
        "held_out_prompt": dev.loc[dev["prompt_id"] == held_out, "prompt"].iloc[0],
        "seen_prompt_test_fraction": SEEN_PROMPT_TEST_FRACTION,
        "screen_val_fraction": SCREEN_VAL_FRACTION,
        "n_folds": N_FOLDS,
        "stratify_on": "prompt_id x label",
        "sizes": {
            "development": len(dev),
            "test": len(test),
            "test_unseen_prompt": int((test["test_slice"] == "unseen_prompt").sum()),
            "test_seen_prompt": int((test["test_slice"] == "seen_prompt").sum()),
            "trainpool": len(pool),
            "screen_train": int((folds["screen_split"] == "train").sum()),
            "screen_val": int((folds["screen_split"] == "val").sum()),
            "cv_folds": folds["cv_fold"].value_counts().sort_index().tolist(),
        },
        "md5": {
            config.DEVELOPMENT_CSV.name: md5(config.DEVELOPMENT_CSV),
            **{path.name: hashlib.md5(data).hexdigest() for path, data in outputs.items()},
        },
    }

    if config.SPLIT_MANIFEST.exists() and not args.force:
        locked = json.loads(config.SPLIT_MANIFEST.read_text())
        mismatched = [name for name, digest in manifest["md5"].items() if locked["md5"].get(name) != digest]
        mismatched += [path.name for path in outputs if not path.exists() or md5(path) != locked["md5"][path.name]]
        if mismatched:
            sys.exit(f"Splits are locked, but these don't match split_manifest.json: {sorted(set(mismatched))}. "
                     "Investigate instead of overwriting.")
        print("Splits already exist; regenerated them in memory and they match split_manifest.json. Nothing written.")
    else:
        config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
        for path, data in outputs.items():
            path.write_bytes(data)
        config.SPLIT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Wrote {', '.join(path.name for path in outputs)} and {config.SPLIT_MANIFEST.name}.")

    print(f"\nHeld-out (unseen) prompt: {held_out}: {manifest['held_out_prompt'][:100]}")
    print(f"Sizes: {json.dumps(manifest['sizes'])}")
    print_counts(test, pool, folds)


if __name__ == "__main__":
    main()
