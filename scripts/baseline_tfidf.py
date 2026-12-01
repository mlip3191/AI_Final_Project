"""Approach 0: TF-IDF + logistic regression baselines on the train pool (docs/PLAN.md §2 and Phase 1).

Runs word 1-2-gram and char_wb 2-5-gram features under 5-fold CV and leave-one-prompt-out. Model input is
the essay text only. Never reads test.csv.

Each run appends one row to results/experiments.csv (metrics = mean over folds), and writes per-fold detail
to results/runs/<run_id>.json and out-of-fold predictions to results/oof/<run_id>.csv.
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, metrics  # noqa: E402
from src.data import load_trainpool, normalize_newlines  # noqa: E402
from src.experiment_log import append_experiment, git_commit  # noqa: E402

FEATURES = {
    "word12": {"analyzer": "word", "ngram_range": (1, 2), "sublinear_tf": True, "min_df": 2},
    "char25": {"analyzer": "char_wb", "ngram_range": (2, 5), "sublinear_tf": True, "min_df": 2},
}
CLASSIFIER = {"class_weight": "balanced", "C": 1.0, "max_iter": 5000, "random_state": config.SPLIT_SEED}
SCHEMES = {
    "cv5": ("cv_fold", "trainpool 5-fold stratified CV (prompt_id x label)"),
    "lopo": ("lopo_group", "trainpool leave-one-prompt-out"),
}
METRIC_NAMES = ["auc", "balanced_accuracy", "macro_f1"]


def run(pool: pd.DataFrame, feature_name: str, scheme: str, stamp: str) -> dict:
    fold_column, scheme_description = SCHEMES[scheme]
    texts = pool["essay"].map(normalize_newlines)
    y = pool["binary_label"].to_numpy()
    p_ai = np.zeros(len(pool))
    logit = np.zeros(len(pool))
    per_fold = []

    start = time.perf_counter()
    for fold in sorted(pool[fold_column].unique(), key=int):
        val = (pool[fold_column] == fold).to_numpy()
        model = make_pipeline(TfidfVectorizer(**FEATURES[feature_name]), LogisticRegression(**CLASSIFIER))
        model.fit(texts[~val], y[~val])
        p_ai[val] = model.predict_proba(texts[val])[:, 1]
        logit[val] = model.decision_function(texts[val])
        per_fold.append({"fold": str(fold), "n": int(val.sum()), **metrics.binary_metrics(y[val], p_ai[val])})
    minutes = (time.perf_counter() - start) / 60

    y_pred = metrics.predict_labels(p_ai)
    mean = {m: float(np.mean([f[m] for f in per_fold])) for m in METRIC_NAMES}
    sd = {m: float(np.std([f[m] for f in per_fold], ddof=1)) for m in METRIC_NAMES}
    pooled = metrics.binary_metrics(y, p_ai)
    by_label = metrics.accuracy_by_group(y, y_pred, pool["label"])
    run_id = f"tfidf-{feature_name}-{scheme}-{stamp}"
    cfg = {"features": FEATURES[feature_name], "classifier": CLASSIFIER, "input": "essay text only, newlines normalized"}

    detail = {
        "run_id": run_id,
        "split_scheme": scheme_description,
        "config": cfg,
        "per_fold": per_fold,
        "mean_over_folds": mean,
        "sd_over_folds": sd,
        "pooled_oof": pooled,
        "pooled_oof_confusion": metrics.confusion_matrix(y, y_pred),
        "pooled_oof_accuracy_by_label": by_label,
    }
    for sub in ("runs", "oof"):
        (config.RESULTS_DIR / sub).mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "runs" / f"{run_id}.json").write_text(json.dumps(detail, indent=2) + "\n")
    pd.DataFrame({"essay_id": pool["essay_id"], "fold": pool[fold_column], "p_ai": p_ai, "logit": logit}).to_csv(
        config.RESULTS_DIR / "oof" / f"{run_id}.csv", index=False
    )

    append_experiment({
        "run_id": run_id,
        "date": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "approach": "tfidf-logreg",
        "config": json.dumps(cfg),
        "seed": config.SPLIT_SEED,
        "gpu": "none (CPU)",
        "train_minutes": round(minutes, 2),
        "split_scheme": scheme_description,
        **{m: round(mean[m], 4) for m in METRIC_NAMES},
        "notes": (
            f"mean over {len(per_fold)} folds; sd AUC {sd['auc']:.3f} / BA {sd['balanced_accuracy']:.3f} / "
            f"F1 {sd['macro_f1']:.3f}; pooled OOF AUC {pooled['auc']:.3f}; accuracy by label: "
            + ", ".join(f"{k} {v:.2f}" for k, v in by_label.items())
            + f"; detail in results/runs/{run_id}.json"
        ),
    })
    return {"run_id": run_id, "features": feature_name, "scheme": scheme, **mean,
            **{f"{k} acc": v for k, v in by_label.items()}}


def main() -> None:
    pool = load_trainpool()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    rows = [run(pool, feature_name, scheme, stamp) for feature_name in FEATURES for scheme in SCHEMES]
    table = pd.DataFrame(rows).drop(columns="run_id").set_index(["features", "scheme"])
    print(f"TF-IDF + logistic regression on the train pool ({len(pool)} essays); "
          "metrics are means over folds, accuracy by label from pooled out-of-fold predictions:\n")
    print(table.round(3).to_string())
    print("\nAppended 4 rows to results/experiments.csv.")


if __name__ == "__main__":
    main()
