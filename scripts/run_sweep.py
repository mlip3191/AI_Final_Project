"""Run train.py for several configs and folds, one fresh process per run, then print a leaderboard.

    python scripts/run_sweep.py --configs configs/4a-*.yaml --folds screen

--folds takes screen, all, cv (= cv0..cv4), lopo (= one fold per train-pool prompt), or explicit names such as
cv2 or lopo5. The leaderboard has one line per config, fold scheme (screen, cv, lopo) and epoch, sorted by
validation AUC within each scheme, with balanced accuracy and macro-F1 alongside (mean and sd over the scheme's
folds). Schemes are never averaged together: leave-one-prompt-out measures unseen prompts, CV does not.
The leaderboard is also saved to results/sweeps/sweep-<timestamp>.md.
"""
import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.data import load_trainpool  # noqa: E402

TRAIN_SCRIPT = Path(__file__).resolve().parent / "train.py"
METRICS = ["auc", "balanced_accuracy", "macro_f1"]


def expand_folds(folds: list, prompts: list) -> list:
    expanded = []
    for fold in folds:
        if fold == "cv":
            expanded += [f"cv{k}" for k in range(5)]
        elif fold == "lopo":
            expanded += [f"lopo{p}" for p in sorted(prompts, key=int)]
        else:
            expanded.append(fold)
    return expanded


def leaderboard(details: list) -> pd.DataFrame:
    """One line per (config, scheme, epoch): validation metrics averaged over the scheme's folds, train AUC, cost."""
    rows = []
    for detail in details:
        for epoch in detail["epochs"]:
            val = epoch.get("val", {})
            rows.append({
                "config": detail["config_name"], "scheme": re.sub(r"\d+$", "", detail["fold"]), "epoch": epoch["epoch"],
                "fold": detail["fold"],
                **{f"val_{m}": val.get(m, float("nan")) for m in METRICS},
                "train_auc": epoch["train_sample"]["auc"],
                "peak_gib": detail["peak_train_mem_gib"], "train_min": epoch["train_minutes"],
            })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    grouped = df.groupby(["config", "scheme", "epoch"])
    table = grouped[[f"val_{m}" for m in METRICS] + ["train_auc"]].mean()
    for m in METRICS:
        table[f"val_{m}_sd"] = grouped[f"val_{m}"].std()
    table["folds"] = grouped.size()
    table["peak_gib"] = grouped["peak_gib"].max()
    table["train_min"] = grouped["train_min"].mean()
    return table.reset_index().sort_values(["scheme", "val_auc"], ascending=[True, False], ignore_index=True)


def format_table(table: pd.DataFrame) -> str:
    lines = ["| Config | Scheme | Epoch | Folds | Val AUC | Val BA | Val F1 | Train AUC | Peak GiB | Train min |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for row in table.itertuples(index=False):
        def cell(m):
            mean, sd = getattr(row, f"val_{m}"), getattr(row, f"val_{m}_sd")
            return f"{mean:.3f}" if pd.isna(sd) else f"{mean:.3f} ± {sd:.3f}"
        lines.append(f"| {row.config} | {row.scheme} | {row.epoch} | {row.folds} | {cell('auc')} "
                     f"| {cell('balanced_accuracy')} | {cell('macro_f1')} | {row.train_auc:.3f} | {row.peak_gib:.2f} "
                     f"| {row.train_min:.1f} |")
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--folds", nargs="+", default=["screen"])
    args = parser.parse_args(argv)

    prompts = load_trainpool()["lopo_group"].astype(str).unique().tolist()
    folds = expand_folds(args.folds, prompts)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    details, failed = [], []
    for config_path in args.configs:
        for fold in folds:
            run_id = f"{Path(config_path).stem}-{fold}-{stamp}"
            print(f"\n=== {run_id} ===", flush=True)
            result = subprocess.run([sys.executable, str(TRAIN_SCRIPT), "--config", config_path, "--fold", fold,
                                     "--run-id", run_id], cwd=config.REPO_ROOT)
            detail_path = config.RESULTS_DIR / "runs" / f"{run_id}.json"
            if result.returncode != 0 or not detail_path.exists():
                failed.append(run_id)
                continue
            details.append(json.loads(detail_path.read_text()))

    table = leaderboard(details)
    report = [f"# Sweep {stamp}\n", f"Configs: {', '.join(args.configs)}; folds: {', '.join(folds)}.\n",
              format_table(table) if len(table) else "No completed runs."]
    if failed:
        report.append(f"\nFailed runs: {', '.join(failed)}")
    text = "\n".join(report) + "\n"
    out = config.RESULTS_DIR / "sweeps" / f"sweep-{stamp}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print("\n" + text + f"\nSaved to {out}.")


if __name__ == "__main__":
    main()
