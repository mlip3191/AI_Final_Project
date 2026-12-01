"""Phase 5 step 3: the one evaluation on the locked test set (docs/PLAN.md Prompt 5). The ONLY script that reads
data/splits/test.csv.

    python scripts/evaluate_test.py

Runs predict.py twice in fresh processes on the test essays, giving it only essay_id, prompt_id, prompt and essay:
once with --base-only (the base model, uncalibrated) and once with submission/model/ (the fine-tuned adapter with
predict.py's CALIBRATION). For comparison it also scores the Phase 1 TF-IDF baseline (src/tfidf.py, its fixed
settings, fit on all 336 train-pool essays). Nothing is selected or tuned on these scores. Then writes:

- submission/dev_predictions.csv with EXACTLY essay_id, binary_label, predicted_label_base, p_ai_base,
  predicted_label_finetuned, p_ai_finetuned, one row per test essay in test.csv order;
- results/test_metrics.json: AUC (from p_ai), balanced accuracy and macro-F1 (from the predicted labels) for the
  base, fine-tuned and TF-IDF models, overall and by test_slice, plus confusion matrices and accuracy by 3-class
  label. The two predict.py models' metrics are computed by reading dev_predictions.csv back, so the two agree;
- results/test_essays.csv: per test essay, without its text: slice, label, length, line breaks and all three
  models' p_ai and labels, for the error analysis;
- results/figures/test_roc.png;
- results/test_misclassified.csv: every essay the fine-tuned model got wrong, for the reflection;
- three rows (base, fine-tuned, TF-IDF) in results/experiments.csv.

Run it once, after the adapter and calibration are final. It refuses to run again unless --force is given, and
--force is for reproducing the numbers, never for re-tuning: changing anything because of the test result would
break the rules.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict  # noqa: E402
from src import config, experiment_log, metrics, plotting, tfidf  # noqa: E402
from src.data import line_break_count, load_trainpool, md5, normalize_newlines, read_essays, word_count  # noqa: E402

PREDICT = config.REPO_ROOT / "predict.py"
MODEL_DIR = config.REPO_ROOT / "submission" / "model"
DEV_PREDICTIONS = config.REPO_ROOT / "submission" / "dev_predictions.csv"
PROVENANCE = config.RESULTS_DIR / "final_model.json"
METRICS_OUT = config.RESULTS_DIR / "test_metrics.json"
MISCLASSIFIED_OUT = config.RESULTS_DIR / "test_misclassified.csv"
ESSAYS_OUT = config.RESULTS_DIR / "test_essays.csv"
ROC_FIGURE = "test_roc.png"
INPUT_COLUMNS = ["essay_id", "prompt_id", "prompt", "essay"]
DEV_COLUMNS = ["essay_id", "binary_label", "predicted_label_base", "p_ai_base", "predicted_label_finetuned",
               "p_ai_finetuned"]
MODELS = {"base": "Base model (no adapter)", "finetuned": "Fine-tuned"}  # scored by predict.py
BASELINE = {"tfidf": "TF-IDF baseline"}
TITLES = {**MODELS, **BASELINE}
SLICES = {"overall": "All test essays", "seen_prompt": "Seen prompts", "unseen_prompt": "Unseen prompt"}
EXCERPT_CHARS = 300
BASE_GRAY = "#52514e"
BASELINE_GREEN = "#1baf7a"
SLICE_COLORS = {"seen_prompt": "#2a78d6", "unseen_prompt": "#eb6834"}


def load_test() -> pd.DataFrame:
    """test.csv, after checking it is byte-for-byte the file the split manifest recorded."""
    expected = json.loads(config.SPLIT_MANIFEST.read_text())["md5"]["test.csv"]
    if md5(config.TEST_CSV) != expected:
        sys.exit(f"{config.TEST_CSV} does not match the split manifest's md5; refusing to evaluate.")
    return read_essays(config.TEST_CSV)


def check_model() -> dict:
    """The packaged adapter must be the one results/final_model.json describes, with predict.py's calibration."""
    if not PROVENANCE.exists():
        sys.exit(f"{PROVENANCE} not found; run scripts/package_adapter.py first.")
    provenance = json.loads(PROVENANCE.read_text())
    for name, facts in provenance["files"].items():
        path = MODEL_DIR / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != facts["sha256"]:
            sys.exit(f"{path} is not the packaged adapter in {PROVENANCE}; re-run scripts/package_adapter.py.")
    if provenance["calibration"] != predict.CALIBRATION:
        sys.exit(f"predict.py's CALIBRATION {predict.CALIBRATION} differs from {provenance['calibration']} in "
                 f"{PROVENANCE}; re-run scripts/package_adapter.py.")
    return provenance


def run_predict(input_csv: Path, output_csv: Path, base_only: bool) -> str:
    """predict.py in a fresh process, exactly as the grader runs it. Returns its log (stderr)."""
    command = [sys.executable, str(PREDICT), "--model-dir", str(MODEL_DIR), "--input", str(input_csv),
               "--output", str(output_csv)] + (["--base-only"] if base_only else [])
    result = subprocess.run(command, capture_output=True, text=True, cwd=config.REPO_ROOT)
    sys.stderr.write(result.stderr)
    if result.returncode != 0:
        sys.exit(f"predict.py failed ({'--base-only' if base_only else 'with adapter'}); see its log above.")
    return result.stderr


def tfidf_scores(test: pd.DataFrame) -> np.ndarray:
    """The Phase 1 baseline with its fixed settings, fit on the whole train pool; essay text only."""
    pool = load_trainpool()
    model = tfidf.make_model(tfidf.TEST_FEATURES)
    model.fit(pool["essay"].map(normalize_newlines), pool["binary_label"].astype(int))
    return model.predict_proba(test["essay"].map(normalize_newlines))[:, 1]


def check_output(pred: pd.DataFrame, test: pd.DataFrame, name: str) -> None:
    """predict.py's contract: EXACTLY essay_id, predicted_label, p_ai; one row per input row; ids unchanged."""
    if list(pred.columns) != ["essay_id", "predicted_label", "p_ai"]:
        raise ValueError(f"{name}: predict.py wrote columns {list(pred.columns)}")
    if pred["essay_id"].tolist() != test["essay_id"].tolist():
        raise ValueError(f"{name}: essay ids are not the input ids in input order")
    p_ai = pred["p_ai"].to_numpy(dtype=float)
    if not (np.isfinite(p_ai).all() and ((p_ai >= 0) & (p_ai <= 1)).all()):
        raise ValueError(f"{name}: p_ai must be finite and in [0, 1]")
    if not (pred["predicted_label"].to_numpy() == metrics.predict_labels(p_ai)).all():
        raise ValueError(f"{name}: predicted_label must be 1 exactly when p_ai >= {metrics.THRESHOLD}")


def build_dev_predictions(test: pd.DataFrame, base: pd.DataFrame, finetuned: pd.DataFrame) -> pd.DataFrame:
    for name, pred in (("base", base), ("finetuned", finetuned)):
        check_output(pred, test, name)
    return pd.DataFrame({
        "essay_id": test["essay_id"].to_numpy(),
        "binary_label": test["binary_label"].astype(int).to_numpy(),
        "predicted_label_base": base["predicted_label"].astype(int).to_numpy(),
        "p_ai_base": base["p_ai"].to_numpy(),
        "predicted_label_finetuned": finetuned["predicted_label"].astype(int).to_numpy(),
        "p_ai_finetuned": finetuned["p_ai"].to_numpy(),
    })[DEV_COLUMNS]


def compute_metrics(labeled: pd.DataFrame) -> dict:
    """Per model and slice: AUC from p_ai; balanced accuracy, macro-F1, confusion and by-label accuracy from labels."""
    out = {}
    for model in TITLES:
        out[model] = {}
        for name in SLICES:
            rows = labeled if name == "overall" else labeled[labeled["test_slice"] == name]
            y, pred = rows["binary_label"], rows[f"predicted_label_{model}"]
            out[model][name] = {
                "n": len(rows), "n_human": int((y == 0).sum()), "n_ai_involved": int((y == 1).sum()),
                "auc": metrics.auc(y, rows[f"p_ai_{model}"]),
                "balanced_accuracy": metrics.balanced_accuracy(y, pred),
                "macro_f1": metrics.macro_f1(y, pred),
                "confusion": metrics.confusion_matrix(y, pred),
                "accuracy_by_label": metrics.accuracy_by_group(y, pred, rows["label"]),
            }
    return out


def misclassified(labeled: pd.DataFrame) -> pd.DataFrame:
    wrong = labeled[labeled["predicted_label_finetuned"] != labeled["binary_label"]]
    out = pd.DataFrame({
        "essay_id": wrong["essay_id"],
        "test_slice": wrong["test_slice"],
        "label": wrong["label"],
        "error": np.where(wrong["binary_label"] == 0, "false positive: human essay flagged as AI",
                          "false negative: AI involvement missed"),
        "p_ai_finetuned": wrong["p_ai_finetuned"].round(4),
        "p_ai_base": wrong["p_ai_base"].round(4),
        "p_ai_tfidf": wrong["p_ai_tfidf"].round(4),
        "word_count": wrong["essay"].map(word_count),
        "line_breaks": wrong["essay"].map(line_break_count),
        "excerpt": wrong["essay"].map(lambda e: normalize_newlines(e)[:EXCERPT_CHARS].replace("\n", " ¶ ")),
    })
    return out.sort_values(["error", "p_ai_finetuned"], ascending=[False, False])


def essay_table(labeled: pd.DataFrame) -> pd.DataFrame:
    """One row per test essay, without its text: what the notebook's error analysis needs."""
    return pd.DataFrame({
        "essay_id": labeled["essay_id"], "test_slice": labeled["test_slice"], "label": labeled["label"],
        "binary_label": labeled["binary_label"], "word_count": labeled["essay"].map(word_count),
        "line_breaks": labeled["essay"].map(line_break_count),
        **{f"{kind}_{model}": labeled[f"{kind}_{model}"] for model in TITLES for kind in ("p_ai", "predicted_label")},
    })


def plot_roc(labeled: pd.DataFrame, results: dict) -> None:
    plotting.apply_style()
    fig, axes = plotting.plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)

    def curve(ax, rows, model, label, color):
        fpr, tpr, _ = roc_curve(rows["binary_label"], rows[f"p_ai_{model}"])
        ax.plot(fpr, tpr, color=color, linewidth=2, label=label, drawstyle="steps-post")

    for ax in axes:
        ax.plot([0, 1], [0, 1], color=plotting.AXIS, linewidth=1, linestyle=":")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("False-positive rate (human essays flagged)")
        ax.grid(axis="x", color=plotting.GRID, linewidth=0.6)
    axes[0].set_ylabel("True-positive rate (AI-involved essays caught)")
    for model, color in (("finetuned", plotting.SINGLE_SERIES), ("tfidf", BASELINE_GREEN), ("base", BASE_GRAY)):
        curve(axes[0], labeled, model, f"{TITLES[model]}, AUC {results[model]['overall']['auc']:.3f}", color)
    axes[0].set_title(f"{SLICES['overall']} (n = {len(labeled)})")
    for name, color in SLICE_COLORS.items():
        rows = labeled[labeled["test_slice"] == name]
        curve(axes[1], rows, "finetuned", f"{SLICES[name]} (n = {len(rows)}), AUC "
              f"{results['finetuned'][name]['auc']:.3f}", color)
    axes[1].set_title("Fine-tuned model, by prompt")
    for ax in axes:  # below the plot: the base model's curve can run anywhere, even under the diagonal
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16))
    plotting.save(fig, ROC_FIGURE)


def parse_log(log: str) -> dict:
    found = re.search(r"GPU (.+?); peak memory reserved ([\d.]+) GiB", log)
    return {"gpu": found.group(1), "peak_mem_gib": float(found.group(2))} if found else {"gpu": "", "peak_mem_gib": ""}


def log_rows(results: dict, provenance: dict, logs: dict, stamp: str, commit: str) -> None:
    sizes = results["slices"]
    for model in TITLES:
        m = results["metrics"][model]
        if model in MODELS:
            hardware = parse_log(logs[model])
            setup = {"base_model": provenance["base_model"], "base_revision": provenance["base_revision"],
                     "seed": "n/a (deterministic inference)",
                     "config": {"adapter": provenance["run_id"] if model == "finetuned" else "none (--base-only)",
                                "calibration": results["calibration"][model],
                                "input_format": provenance["input_format"]}}
        else:
            hardware = {"gpu": "none (CPU)", "peak_mem_gib": ""}
            setup = {"base_model": "", "base_revision": "", "seed": config.SPLIT_SEED,
                     "config": results["baseline"][model]}
        experiment_log.append_experiment({
            "run_id": f"test-{model}-{stamp}",
            "date": datetime.now().isoformat(timespec="seconds"),
            "git_commit": commit,
            "approach": "test-evaluation",
            "base_model": setup["base_model"],
            "base_revision": setup["base_revision"],
            "config": json.dumps(setup["config"]),
            "seed": setup["seed"],
            "gpu": hardware["gpu"],
            "peak_mem_gib": hardware["peak_mem_gib"],
            "train_minutes": 0,
            "split_scheme": (f"locked test set ({results['n']}: {sizes['unseen_prompt']} unseen prompt, "
                             f"{sizes['seen_prompt']} seen prompts)"),
            **{k: round(m["overall"][k], 4) for k in ("auc", "balanced_accuracy", "macro_f1")},
            "notes": "; ".join(f"{SLICES[s].lower()} AUC {m[s]['auc']:.3f} BA {m[s]['balanced_accuracy']:.3f}"
                               for s in ("seen_prompt", "unseen_prompt"))
                     + f"; confusion {m['overall']['confusion']}; detail in results/test_metrics.json",
        })


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="reproduce an earlier evaluation (never to re-tune)")
    args = parser.parse_args(argv)
    if METRICS_OUT.exists() and not args.force:
        sys.exit(f"{METRICS_OUT} exists: the test set has already been evaluated once. Use --force only to "
                 "reproduce those numbers, never to re-tune.")

    provenance = check_model()
    test = load_test()
    commit = experiment_log.git_commit()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    logs, preds = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        input_csv = Path(tmp) / "test_input.csv"
        test[INPUT_COLUMNS].to_csv(input_csv, index=False)  # predict.py never sees labels or slices
        for model in MODELS:
            output_csv = Path(tmp) / f"{model}.csv"
            logs[model] = run_predict(input_csv, output_csv, base_only=model == "base")
            preds[model] = pd.read_csv(output_csv, dtype={"essay_id": str})

    DEV_PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    build_dev_predictions(test, preds["base"], preds["finetuned"]).to_csv(DEV_PREDICTIONS, index=False)
    dev = pd.read_csv(DEV_PREDICTIONS, dtype={"essay_id": str})  # every metric comes from the file itself
    labeled = dev.merge(test[["essay_id", "test_slice", "label", "essay"]], on="essay_id", validate="one_to_one")
    labeled["p_ai_tfidf"] = tfidf_scores(labeled)
    labeled["predicted_label_tfidf"] = metrics.predict_labels(labeled["p_ai_tfidf"])

    results = {
        "evaluated": datetime.now().isoformat(timespec="seconds"), "git_commit": commit,
        "test_csv_md5": md5(config.TEST_CSV), "n": len(dev),
        "slices": {name: int((labeled["test_slice"] == name).sum()) for name in ("seen_prompt", "unseen_prompt")},
        "adapter": {"run_id": provenance["run_id"], "epoch": provenance["epoch"],
                    "sha256": provenance["files"]["adapter_model.safetensors"]["sha256"]},
        "calibration": {"base": predict.IDENTITY, "finetuned": predict.CALIBRATION},
        "baseline": {"tfidf": {"features": tfidf.TEST_FEATURES, "vectorizer": tfidf.FEATURES[tfidf.TEST_FEATURES],
                               "classifier": tfidf.CLASSIFIER, "trained_on": "all 336 train-pool essays (essay text)"}},
        "predict_log": {model: log.strip().splitlines()[-4:] for model, log in logs.items()},
        "metrics": compute_metrics(labeled),
    }
    METRICS_OUT.write_text(json.dumps(results, indent=2) + "\n")
    results = json.loads(METRICS_OUT.read_text())  # exactly what was written (tuples become lists)
    plot_roc(labeled, results["metrics"])
    wrong = misclassified(labeled)
    wrong.to_csv(MISCLASSIFIED_OUT, index=False)
    essay_table(labeled).to_csv(ESSAYS_OUT, index=False)
    log_rows(results, provenance, logs, stamp, commit)

    print(f"\nTest set: {results['n']} essays ({results['slices']['unseen_prompt']} unseen prompt, "
          f"{results['slices']['seen_prompt']} seen prompts)\n")
    model_width, slice_width = (max(len(title) for title in titles.values()) + 2 for titles in (TITLES, SLICES))
    print(f"{'':{model_width + slice_width}}{'AUC':>7}{'BA':>7}{'F1':>7}")
    for model, title in TITLES.items():
        for name, slice_title in SLICES.items():
            m = results["metrics"][model][name]
            print(f"{title:{model_width}}{slice_title:{slice_width}}{m['auc']:7.3f}{m['balanced_accuracy']:7.3f}"
                  f"{m['macro_f1']:7.3f}")
    print(f"\nFine-tuned confusion (overall): {results['metrics']['finetuned']['overall']['confusion']}")
    print(f"{len(wrong)} misclassified essays -> {MISCLASSIFIED_OUT}")
    print(f"Wrote {DEV_PREDICTIONS}, {METRICS_OUT}, {ESSAYS_OUT}, {config.FIGURES_DIR / ROC_FIGURE}")
    return results


if __name__ == "__main__":
    main()
