"""Tables and figures for notebooks/submission.ipynb, built only from files the project's scripts wrote.

Nothing here trains or scores a model, and nothing reads data/splits/test.csv: every test-set number comes from
results/test_metrics.json, results/test_essays.csv and submission/dev_predictions.csv, which
scripts/evaluate_test.py wrote. Each function returns a DataFrame (or a figure path) for the notebook to display.
"""
import hashlib
import io
import json
import re
import subprocess
import zipfile
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import predict
from src import config, metrics, plotting, tfidf
from src.data import load_trainpool

SUBMISSION_DIR = config.REPO_ROOT / "submission"
REQUIREMENTS = SUBMISSION_DIR / "requirements.txt"
DEV_PREDICTIONS = SUBMISSION_DIR / "dev_predictions.csv"
PROMPT_EXAMPLES = SUBMISSION_DIR / "prompt_examples.jsonl"
FINAL_CONFIG = config.REPO_ROOT / "configs" / "final.yaml"
FINAL_MODEL = config.RESULTS_DIR / "final_model.json"
TEST_METRICS = config.RESULTS_DIR / "test_metrics.json"
TEST_ESSAYS = config.RESULTS_DIR / "test_essays.csv"
MISCLASSIFIED = config.RESULTS_DIR / "test_misclassified.csv"
EXPLORATION = config.RESULTS_DIR / "exploration_summary.md"
CALIBRATION_NOTE = config.RESULTS_DIR / "calibration.md"
LOSS_FIGURE = "final_loss.png"

SUBMISSION_FILES = ["submission.ipynb", "model.zip", "predict.py", "requirements.txt", "dev_predictions.csv",
                    "prompt_examples.jsonl"]
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors"]
DEV_COLUMNS = ["essay_id", "binary_label", "predicted_label_base", "p_ai_base", "predicted_label_finetuned",
               "p_ai_finetuned"]
CHOSEN_CONFIG = "4a-qwen3-4b"  # configs/final.yaml has its settings (tests/test_train.py checks)
PHASE5_COMMIT = "41f97a5"  # the first test evaluation, before this notebook retrained the adapter
TITLES = {"finetuned": "Fine-tuned", "tfidf": "TF-IDF baseline", "base": "Base model (no adapter)"}
SLICES = {"overall": "All test essays", "seen_prompt": "Seen prompts", "unseen_prompt": "Unseen prompt"}
LINE_BREAK_BINS = [(0, 0, "none"), (1, 5, "1–5"), (6, np.inf, "6 or more")]
WORD_BINS = [(0, 349, "under 350"), (350, 399, "350–399"), (400, np.inf, "400 or more")]


def pct(value: float) -> str:
    return f"{value:.0%}"


def git_show(commit: str, path: str) -> str:
    return subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True, text=True, check=True,
                          cwd=config.REPO_ROOT).stdout


# §2 Setup

def pinned_versions(path: Path = REQUIREMENTS) -> dict:
    """name -> version for each name==version line of requirements.txt."""
    lines = [line.strip() for line in Path(path).read_text().splitlines()]
    return dict(line.split("==", 1) for line in lines if "==" in line and not line.startswith("#"))


def version_table(path: Path = REQUIREMENTS) -> pd.DataFrame:
    def installed(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return "not installed"

    table = pd.DataFrame([{"package": name, "pinned": version, "installed": installed(name)}
                          for name, version in pinned_versions(path).items()])
    table["match"] = table["pinned"] == table["installed"]
    return table.set_index("package")


def model_facts() -> pd.DataFrame:
    base = predict.DEFAULT_BASE_MODEL
    revision = predict.BASE_REVISIONS[base]
    rows = [
        ("Base model", f"{base} @ {revision}"),
        ("Tokenizer", f"{base} @ {revision} (the base model's own tokenizer and chat template)"),
        ("Loaded as", "4-bit NF4 with double quantization (bitsandbytes), fp16 compute, entirely on the GPU"),
        ("Split seed (data/splits/)", json.loads(config.SPLIT_MANIFEST.read_text())["seed"]),
        ("Training seed (configs/final.yaml: weights, data order)", yaml.safe_load(FINAL_CONFIG.read_text())["seed"]),
        ("TF-IDF classifier and bootstrap seed", tfidf.CLASSIFIER["random_state"]),
    ]
    return pd.DataFrame(rows, columns=["item", "value"]).astype(str).set_index("item")


# §3 Data and splits

def split_table() -> pd.DataFrame:
    manifest = json.loads(config.SPLIT_MANIFEST.read_text())
    sizes = manifest["sizes"]
    n_prompts = load_trainpool()["prompt_id"].nunique()
    rows = [
        ("Development set", sizes["development"], "every labeled essay, 8 writing prompts"),
        ("Locked test set", sizes["test"],
         f"all {sizes['test_unseen_prompt']} essays of prompt {manifest['held_out_prompt_id']} (never trained on) "
         f"+ {sizes['test_seen_prompt']} from the other prompts ({manifest['seen_prompt_test_fraction']:.0%} of "
         f"each, stratified by {manifest['stratify_on']})"),
        ("Train pool", sizes["trainpool"], "everything else: training, exploration, calibration"),
        ("Screening split (steps 4a–4g)", f"{sizes['screen_train']} / {sizes['screen_val']}",
         "train / validation, inside the train pool"),
        ("5-fold CV (step 4h, calibration)", " / ".join(map(str, sizes["cv_folds"])),
         f"validation essays per fold, stratified by {manifest['stratify_on']}"),
        ("Leave-one-prompt-out (step 4h)", f"{n_prompts} folds", "each train-pool prompt held out once"),
    ]
    return pd.DataFrame(rows, columns=["split", "essays", "how"]).astype(str).set_index("split")


def class_mix() -> pd.DataFrame:
    pool = load_trainpool()
    table = pd.crosstab(pool["prompt_id"], pool["label"], margins=True, margins_name="all")[config.LABELS + ["all"]]
    table.index.name = "train-pool prompt"
    return table


# §4 Input format and calibration

def prompt_examples() -> list:
    return [json.loads(line) for line in PROMPT_EXAMPLES.read_text(encoding="utf-8").splitlines()]


def markdown_section(path: Path, heading: str, tables_only: bool = False) -> str:
    """The body of the `## heading` section of a results/*.md file (its ### headings demoted to ####)."""
    text = Path(path).read_text(encoding="utf-8")
    found = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
    if not found:
        raise KeyError(f"no '## {heading}' section in {path}")
    lines = found.group(1).strip().splitlines()
    if tables_only:
        lines = [line for line in lines if line.startswith("|")]
    return "\n".join(re.sub(r"^### ", "#### ", line) for line in lines)


def exploration_cost() -> str:
    """How much GPU time re-running the logged exploration would take, from results/experiments.csv."""
    log = pd.read_csv(config.RESULTS_DIR / "experiments.csv", dtype=str)
    runs = log[(log["approach"] == "qlora-finetune") & ~log["run_id"].str.startswith("final-")].copy()
    runs["run"] = runs["run_id"].str.replace(r"-e\d+$", "", regex=True)
    minutes = runs.groupby("run")["train_minutes"].apply(lambda m: m.astype(float).max())
    gpus = ", ".join(sorted(runs["gpu"].unique()))
    return (f"{len(minutes)} fine-tuning runs took {minutes.sum() / 60:.1f} hours of training on {gpus}, "
            "plus scoring each epoch's checkpoint")


def exploration_tables() -> str:
    """Every logged exploration run, the TF-IDF comparison and the leakage checks; not the written reasoning."""
    return "\n\n".join([
        "### Every run", markdown_section(EXPLORATION, "Every run"),
        "### Pooled out-of-fold comparison with the TF-IDF baseline",
        markdown_section(EXPLORATION, "Compared with the TF-IDF baseline", tables_only=True),
        "### Leakage checks", markdown_section(EXPLORATION, "Too good to be true? Leakage checks"),
    ])


# §6 Final training

def final_run() -> tuple:
    """results/final_model.json (written by package_adapter.py) and the training run it packaged."""
    provenance = json.loads(FINAL_MODEL.read_text())
    run = json.loads((config.RESULTS_DIR / "runs" / f"{provenance['run_id']}.json").read_text())
    return provenance, run


def final_run_table(provenance: dict, run: dict) -> pd.DataFrame:
    cfg = run["config"]
    rows = [
        ("Run", run["run_id"]),
        ("Config", f"configs/final.yaml (the settings of {CHOSEN_CONFIG})"),
        ("Code commit", run["git_commit"]),
        ("Base model", f"{provenance['base_model']} @ {provenance['base_revision']}"),
        ("Training essays", f"{run['n_train']}, the whole train pool"),
        ("Epochs × steps per epoch", f"{cfg['epochs']} × {run['steps_per_epoch']}"),
        ("Effective batch", f"{cfg['batch_size'] * cfg['grad_accum']} ({cfg['batch_size']} per step × "
                            f"{cfg['grad_accum']} accumulated)"),
        ("LoRA", f"rank {cfg['lora_r']}, alpha {cfg['lora_alpha']}, dropout {cfg['lora_dropout']}, on "
                 f"{', '.join(cfg['target_modules'])}"),
        ("Optimizer schedule", f"learning rate {cfg['learning_rate']:g}, {cfg['scheduler']}, warmup "
                               f"{cfg['warmup_ratio']:.0%}, weight decay {cfg['weight_decay']}"),
        ("Max input length", f"{cfg['max_seq_length']} tokens"),
        ("Seed", cfg["seed"]),
        ("Checkpoint used", f"{provenance['checkpoint']} (epoch {provenance['epoch']} of "
                            f"{provenance['epochs_configured']})"),
        ("GPU, training precision", f"{run['gpu']}, {run['compute_dtype']}"),
        ("Peak GPU memory reserved, training", f"{run['peak_train_mem_gib']:.2f} GiB (limit about 14 GiB)"),
        ("Training time", f"{provenance['train_minutes']:.1f} minutes"),
        ("adapter_model.safetensors sha256", provenance["files"]["adapter_model.safetensors"]["sha256"]),
        ("model.zip", f"{provenance['model_zip']['bytes'] / 2**20:.1f} MiB: "
                      f"{', '.join(provenance['model_zip']['contents'])}"),
    ]
    return pd.DataFrame(rows, columns=["item", "value"]).astype(str).set_index("item")


def plot_loss(run: dict) -> Path:
    history = pd.DataFrame(run["loss_history"])
    plotting.apply_style()
    fig, ax = plotting.plt.subplots(figsize=(7, 3.2))
    for epoch in range(1, run["config"]["epochs"]):
        ax.axvline(epoch * run["steps_per_epoch"] + 0.5, color=plotting.AXIS, linewidth=1, linestyle=":")
    ax.plot(history["step"], history["loss"], color=plotting.SINGLE_SERIES, linewidth=1.5)
    ax.set_xlim(0.5, history["step"].max() + 0.5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(f"Optimizer step ({run['steps_per_epoch']} per epoch; dotted lines end each epoch)")
    ax.set_ylabel("Training loss (answer letter)")
    ax.set_title(f"Training loss, {run['run_id']}")
    plotting.save(fig, LOSS_FIGURE)
    return config.FIGURES_DIR / LOSS_FIGURE


# §7 Training vs. unseen performance

def raw_logit(p_ai) -> np.ndarray:
    """Undo predict.py's calibration: the A/B logit difference behind a calibrated p_ai."""
    p = np.asarray(p_ai, dtype=float)
    return (np.log(p) - np.log1p(-p) - predict.CALIBRATION["b"]) / predict.CALIBRATION["a"]


def scores(y, logit_diff, calibration: dict) -> dict:
    return metrics.binary_metrics(y, predict.calibrate(np.asarray(logit_diff, dtype=float), calibration))


def oof_predictions(scheme: str, epoch: int) -> pd.DataFrame:
    """Pooled out-of-fold predictions of the chosen config: each train-pool essay once, by a model that never saw it."""
    files = sorted((config.RESULTS_DIR / "oof").glob(f"{CHOSEN_CONFIG}-{scheme}[0-9]*-e{epoch}.csv"))
    oof = pd.concat([pd.read_csv(path, dtype={"essay_id": str}) for path in files], ignore_index=True)
    pool = load_trainpool()[["essay_id", "binary_label", "label"]]
    if sorted(oof["essay_id"]) != sorted(pool["essay_id"]):
        raise ValueError(f"the {scheme} out-of-fold files do not cover the train pool exactly once")
    return oof.merge(pool, on="essay_id", validate="one_to_one")


def train_vs_unseen(run: dict, include_test: bool = False) -> pd.DataFrame:
    """AUC and the 0.5-threshold metrics, raw (logit difference >= 0) and with predict.py's calibration."""
    epoch = run["config"]["epochs"]
    sample = next(e for e in run["epochs"] if e["epoch"] == epoch)["train_sample"]  # scored uncalibrated
    rows = [{"data": f"Training sample: {sample['n']} essays the final adapter trained on", "essays": sample["n"],
             "AUC": sample["auc"], "BA raw": sample["balanced_accuracy"], "BA calibrated": np.nan,
             "macro-F1 raw": sample["macro_f1"], "macro-F1 calibrated": np.nan}]
    sources = [(f"5-fold CV out-of-fold ({CHOSEN_CONFIG}, epoch {epoch})", oof_predictions("cv", epoch)),
               (f"Leave-one-prompt-out out-of-fold ({CHOSEN_CONFIG}, epoch {epoch})", oof_predictions("lopo", epoch))]
    if include_test:
        essays = pd.read_csv(TEST_ESSAYS, dtype={"essay_id": str})
        essays["logit_diff"] = raw_logit(essays["p_ai_finetuned"])
        sources += [(f"Test: {title.lower()}", essays if name == "overall" else essays[essays["test_slice"] == name])
                    for name, title in SLICES.items()]
    for name, frame in sources:
        raw = scores(frame["binary_label"], frame["logit_diff"], predict.IDENTITY)
        calibrated = scores(frame["binary_label"], frame["logit_diff"], predict.CALIBRATION)
        rows.append({"data": name, "essays": len(frame), "AUC": raw["auc"], "BA raw": raw["balanced_accuracy"],
                     "BA calibrated": calibrated["balanced_accuracy"], "macro-F1 raw": raw["macro_f1"],
                     "macro-F1 calibrated": calibrated["macro_f1"]})
    return pd.DataFrame(rows).set_index("data").round(3)


# §8 Test evaluation

def load_test_metrics() -> dict:
    return json.loads(TEST_METRICS.read_text())


def load_test_essays() -> pd.DataFrame:
    return pd.read_csv(TEST_ESSAYS, dtype={"essay_id": str})


def test_table(results: dict) -> pd.DataFrame:
    rows = []
    for model, title in TITLES.items():
        for name, slice_title in SLICES.items():
            m = results["metrics"][model][name]
            c = m["confusion"]
            rows.append({"model": title, "test essays": slice_title, "n": m["n"], "AUC": m["auc"],
                         "BA": m["balanced_accuracy"], "macro-F1": m["macro_f1"],
                         "humans cleared": pct(c["tn"] / (c["tn"] + c["fp"])),
                         "AI-involved caught": pct(c["tp"] / (c["tp"] + c["fn"]))})
    return pd.DataFrame(rows).set_index(["model", "test essays"]).round(3)


def confusion(results: dict, model: str = "finetuned", name: str = "overall") -> pd.DataFrame:
    c = results["metrics"][model][name]["confusion"]
    return pd.DataFrame([[c["tn"], c["fp"]], [c["fn"], c["tp"]]],
                        index=pd.Index(["Human-written", "AI-involved"], name="actual"),
                        columns=pd.Index(["predicted human", "predicted AI-involved"], name=TITLES[model]))


def check_against_dev_predictions(results: dict) -> pd.DataFrame:
    """Recompute every base and fine-tuned number in the results table from submission/dev_predictions.csv."""
    dev = pd.read_csv(DEV_PREDICTIONS, dtype={"essay_id": str})
    essays = load_test_essays()
    assert list(dev.columns) == DEV_COLUMNS, f"dev_predictions.csv has columns {list(dev.columns)}"
    assert dev["essay_id"].tolist() == essays["essay_id"].tolist() and len(dev) == results["n"]
    rows = []
    for model in ("base", "finetuned"):
        assert (dev[f"predicted_label_{model}"] == metrics.predict_labels(dev[f"p_ai_{model}"])).all()
        for name in SLICES:
            part = dev if name == "overall" else dev[(essays["test_slice"] == name).to_numpy()]
            y, labels = part["binary_label"], part[f"predicted_label_{model}"]
            recomputed = {"auc": metrics.auc(y, part[f"p_ai_{model}"]),
                          "balanced_accuracy": metrics.balanced_accuracy(y, labels),
                          "macro_f1": metrics.macro_f1(y, labels)}
            rows += [{"model": TITLES[model], "test essays": SLICES[name], "metric": metric,
                      "in test_metrics.json": results["metrics"][model][name][metric],
                      "from dev_predictions.csv": value} for metric, value in recomputed.items()]
    table = pd.DataFrame(rows)
    differ = table[table["in test_metrics.json"] != table["from dev_predictions.csv"]]
    assert differ.empty, f"{len(differ)} numbers differ from dev_predictions.csv:\n{differ}"
    return table.set_index(["model", "test essays", "metric"])


def calibration_effect() -> pd.DataFrame:
    """The fine-tuned model on the test set with and without predict.py's calibration (AUC is unchanged by it)."""
    essays = load_test_essays()
    logit_diff = raw_logit(essays["p_ai_finetuned"])
    rows = []
    for name, title in SLICES.items():
        part = np.ones(len(essays), bool) if name == "overall" else (essays["test_slice"] == name).to_numpy()
        y = essays.loc[part, "binary_label"].to_numpy()
        for label, calibration in (("raw (logit difference >= 0)", predict.IDENTITY),
                                   (f"calibrated (b = {predict.CALIBRATION['b']:g})", predict.CALIBRATION)):
            pred = metrics.predict_labels(predict.calibrate(logit_diff[part], calibration))
            rows.append({"test essays": title, "threshold": label, "BA": metrics.balanced_accuracy(y, pred),
                         "macro-F1": metrics.macro_f1(y, pred), "humans cleared": pct((pred[y == 0] == 0).mean()),
                         "AI-involved caught": pct((pred[y == 1] == 1).mean())})
    return pd.DataFrame(rows).set_index(["test essays", "threshold"]).round(3)


def compare_with_phase5() -> pd.DataFrame:
    """This notebook's retrained adapter against the Phase 5 one (same config and seed): a reproducibility check."""
    then = pd.read_csv(io.StringIO(git_show(PHASE5_COMMIT, "submission/dev_predictions.csv")), dtype={"essay_id": str})
    then_model = json.loads(git_show(PHASE5_COMMIT, "results/final_model.json"))
    now = pd.read_csv(DEV_PREDICTIONS, dtype={"essay_id": str})
    now_model = json.loads(FINAL_MODEL.read_text())
    assert then["essay_id"].tolist() == now["essay_id"].tolist()

    def sha(model):
        return model["files"]["adapter_model.safetensors"]["sha256"]

    def summary(frame):
        y, p = frame["binary_label"], frame["p_ai_finetuned"]
        return (f"AUC {metrics.auc(y, p):.3f}, BA {metrics.balanced_accuracy(y, metrics.predict_labels(p)):.3f}, "
                f"macro-F1 {metrics.macro_f1(y, metrics.predict_labels(p)):.3f}")

    flipped = now.loc[now["predicted_label_finetuned"] != then["predicted_label_finetuned"], "essay_id"].tolist()
    change = {model: (now[f"p_ai_{model}"] - then[f"p_ai_{model}"]).abs().max() for model in ("base", "finetuned")}
    rows = [
        ("Adapter run", then_model["run_id"], now_model["run_id"]),
        ("adapter_model.safetensors sha256", sha(then_model)[:16], sha(now_model)[:16]),
        ("Fine-tuned on the test set", summary(then), summary(now)),
        ("Largest change in fine-tuned p_ai", "", f"{change['finetuned']:.4f}"),
        ("Essays whose fine-tuned label changed", "", f"{len(flipped)} {flipped if flipped else ''}".strip()),
        ("Largest change in base-model p_ai", "", f"{change['base']:.4f}"),
    ]
    return pd.DataFrame(rows, columns=["", f"Phase 5 (commit {PHASE5_COMMIT})", "This notebook"]).set_index("")


# §9 Error analysis

def accuracy_by_label(results: dict) -> pd.DataFrame:
    essays = load_test_essays()
    table = pd.DataFrame({"test essays": essays["label"].value_counts()}).reindex(config.LABELS)
    for model in TITLES:
        names = SLICES if model == "finetuned" else ["overall"]
        for name in names:
            column = f"{TITLES[model]}: {SLICES[name].lower()}"
            shares = results["metrics"][model][name]["accuracy_by_label"]
            table[column] = [pct(shares[label]) if label in shares else "–" for label in table.index]
    table.index.name = "share classified correctly"
    return table


def errors_by_feature(essays: pd.DataFrame) -> pd.DataFrame:
    """Human essays wrongly flagged, and AI-involved essays missed, by line breaks and length."""
    rows = []
    for group, target in (("Human-written: flagged as AI", 0), ("AI-involved: missed", 1)):
        part = essays[essays["binary_label"] == target]
        for feature, column, bins in (("line breaks", "line_breaks", LINE_BREAK_BINS),
                                      ("words", "word_count", WORD_BINS)):
            for low, high, label in bins:
                cell = part[part[column].between(low, high)]
                row = {"essays": group, "feature": feature, "bin": label, "n": len(cell)}
                for model in ("finetuned", "tfidf"):
                    wrong = int((cell[f"predicted_label_{model}"] != target).sum())
                    row[f"{TITLES[model]} wrong"] = f"{wrong} ({wrong / len(cell):.0%})" if len(cell) else "–"
                rows.append(row)
    return pd.DataFrame(rows).set_index(["essays", "feature", "bin"])


def misclassified_table(excerpt_chars: int = 160) -> pd.DataFrame:
    wrong = pd.read_csv(MISCLASSIFIED, dtype={"essay_id": str})
    wrong["error"] = wrong["error"].str.split(":").str[0]
    wrong["excerpt"] = wrong["excerpt"].str.slice(0, excerpt_chars) + "…"
    columns = ["essay_id", "test_slice", "label", "error", "p_ai_finetuned", "p_ai_tfidf", "p_ai_base", "word_count",
               "line_breaks", "excerpt"]
    return wrong[columns].set_index("essay_id")


# §10 One-essay demo

def demo_essay() -> tuple:
    """The first prompt example's essay (a train-pool essay) in the evaluation format, and its true label."""
    record = prompt_examples()[0]
    pool = load_trainpool()
    row = pool[pool["essay_id"] == record["essay_id"]][["essay_id", "prompt_id", "prompt", "essay"]]
    return row.reset_index(drop=True), record["label"]


# §11 Reflection

def detector_rates(results: dict) -> dict:
    c = results["metrics"]["finetuned"]["overall"]["confusion"]
    return {"sensitivity": c["tp"] / (c["tp"] + c["fn"]), "specificity": c["tn"] / (c["tn"] + c["fp"]),
            "test_prevalence": (c["tp"] + c["fn"]) / sum(c.values())}


def base_rate_table(results: dict, prevalences=(0.05, 0.10, 0.25)) -> pd.DataFrame:
    """Per 1,000 essays at a given share of AI involvement, using the test set's sensitivity and specificity."""
    rates = detector_rates(results)
    rows = []
    for prevalence in (*prevalences, rates["test_prevalence"]):
        ai = 1000 * prevalence
        caught = rates["sensitivity"] * ai
        humans_flagged = (1 - rates["specificity"]) * (1000 - ai)
        rows.append({"AI-involved share": pct(prevalence) + (" (this test set)" if prevalence not in prevalences
                                                             else ""),
                     "AI-involved per 1,000": round(ai), "of them flagged": round(caught),
                     "humans flagged": round(humans_flagged),
                     "flags that are human": pct(humans_flagged / (caught + humans_flagged))})
    return pd.DataFrame(rows).set_index("AI-involved share")


def reflection_numbers(results: dict, essays: pd.DataFrame) -> pd.DataFrame:
    """Facts to cite in the reflection, each computed from the test results."""
    m = results["metrics"]["finetuned"]
    rates = detector_rates(results)
    humans = essays[essays["binary_label"] == 0]
    false_pos = humans[humans["predicted_label_finetuned"] == 1].sort_values("p_ai_finetuned", ascending=False)
    missed = essays[(essays["binary_label"] == 1) & (essays["predicted_label_finetuned"] == 0)]

    def count(name, key):
        c = m[name]["confusion"]
        wrong, total = (c["fp"], c["fp"] + c["tn"]) if key == "fp" else (c["fn"], c["fn"] + c["tp"])
        return f"{wrong} of {total} ({wrong / total:.0%})"

    rows = [("Sensitivity / specificity (all test essays)", f"{rates['sensitivity']:.3f} / {rates['specificity']:.3f}")]
    rows += [(f"Human essays flagged as AI, {SLICES[name].lower()}", count(name, "fp")) for name in SLICES]
    rows += [(f"AI-involved essays missed, {SLICES[name].lower()}", count(name, "fn")) for name in SLICES]
    rows += [("Missed essays by label", ", ".join(f"{label} {n}" for label, n in
                                                  missed["label"].value_counts().items()))]
    rows += [(f"False positive: essay {r.essay_id}", f"p_ai {r.p_ai_finetuned:.3f} ({r.test_slice}), {r.word_count} "
              f"words, {r.line_breaks} line breaks; TF-IDF p_ai {r.p_ai_tfidf:.3f}") for r in false_pos.itertuples()]
    rho = humans["p_ai_finetuned"].corr(humans["line_breaks"], method="spearman")
    rows += [("Spearman ρ of p_ai with line breaks, test human essays", f"{rho:.2f}"),
             ("Unseen vs. seen prompt AUC", f"{m['unseen_prompt']['auc']:.3f} vs. {m['seen_prompt']['auc']:.3f}")]
    return pd.DataFrame(rows, columns=["fact", "value"]).set_index("fact")


# §12 Submission manifest

def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest() -> pd.DataFrame:
    """The six deliverables in submission/, with sizes and checksums, after checking model.zip and the CSV."""
    with zipfile.ZipFile(SUBMISSION_DIR / "model.zip") as archive:
        assert sorted(archive.namelist()) == ADAPTER_FILES, f"model.zip holds {archive.namelist()}"
    assert sha256(SUBMISSION_DIR / "model.zip") == json.loads(FINAL_MODEL.read_text())["model_zip"]["sha256"]
    assert list(pd.read_csv(DEV_PREDICTIONS, nrows=0).columns) == DEV_COLUMNS
    rows = []
    for name in SUBMISSION_FILES:
        path = SUBMISSION_DIR / name
        if path.exists():
            rows.append({"file": name, "bytes": path.stat().st_size, "sha256": sha256(path)})
        else:
            rows.append({"file": name, "bytes": "", "sha256": "this notebook: saved with its outputs after the run"
                         if name == "submission.ipynb" else "MISSING"})
    return pd.DataFrame(rows).set_index("file")
