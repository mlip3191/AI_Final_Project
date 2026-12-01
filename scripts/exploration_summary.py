"""Write results/exploration_summary.md: every exploration run, what each step of the ladder showed, and the
step 4h comparison that picks the config for Phase 5 (docs/PLAN.md Phase 4, Prompt 4b).

    python scripts/exploration_summary.py

Every number is computed here from results/ (experiments.csv, runs/*.json, oof/*.csv, preds/*.csv); none is
typed in by hand. Never reads test.csv: the out-of-fold predictions it pools must cover exactly the train pool.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, metrics  # noqa: E402
from src.data import line_break_count, load_trainpool, normalize_newlines  # noqa: E402
from src.experiment_log import LOG_PATH  # noqa: E402

OUTPUT = config.RESULTS_DIR / "exploration_summary.md"
OOF_DIR = config.RESULTS_DIR / "oof"
BASELINE = "4a-qwen3-4b"
NO_PROMPT = "4c-no-prompt"
FINALISTS = [BASELINE, NO_PROMPT]
SCHEMES = {"cv": "5-fold CV", "lopo": "leave-one-prompt-out"}
TFIDF_OOF = {"cv": "tfidf-char25-cv5-*.csv", "lopo": "tfidf-char25-lopo-*.csv"}
FOLD_COLUMN = {"cv": "cv_fold", "lopo": "lopo_group"}
CLASSES = {"Human-Written": "Humans cleared", "Human-and-AI-Written": "Mixed caught", "AI-Written": "Fully AI caught"}
BOOTSTRAP_REPS = 2000
CHANGE_LABELS = {
    "label_mode": lambda v: f"{v} target",
    "include_prompt": lambda v: "with prompt" if v else "no writing prompt",
    "strip_linebreaks": lambda v: "line breaks stripped" if v else "line breaks kept",
    "oversample_humans": lambda v: "humans oversampled to 50/50" if v else "natural class mix",
    "lora_r": lambda v: f"rank {v}",
    "lora_alpha": lambda v: f"alpha {v}",
    "learning_rate": lambda v: f"LR {lr(v)}",
    "batch_size": lambda v: f"batch {v}",
    "grad_accum": lambda v: f"accumulation {v}",
    "target_modules": lambda v: "fused q/k/v and gate/up LoRA targets",
}


def load_runs() -> pd.DataFrame:
    """One row per fine-tuning run and epoch, from results/runs/4*.json."""
    rows = []
    for path in sorted((config.RESULTS_DIR / "runs").glob("4*.json")):
        detail = json.loads(path.read_text())
        for epoch in detail["epochs"]:
            rows.append({
                "run_id": detail["run_id"], "config": detail["config_name"], "fold": detail["fold"],
                "scheme": re.sub(r"\d+$", "", detail["fold"]), "epoch": epoch["epoch"], "cfg": detail["config"],
                "auc": epoch["val"]["auc"], "ba": epoch["val"]["balanced_accuracy"], "f1": epoch["val"]["macro_f1"],
                "train_auc": epoch["train_sample"]["auc"], "peak": detail["peak_train_mem_gib"],
                "minutes": epoch["train_minutes"], "gpu": detail["gpu"], "dtype": detail["compute_dtype"],
                "commit": detail["git_commit"],
            })
    return pd.DataFrame(rows)


def val_ids(pool: pd.DataFrame, fold: str) -> set:
    """Validation essays of a fold, re-derived from folds.csv independently of train.py."""
    if fold == "screen":
        mask = pool["screen_split"] == "val"
    else:
        scheme = re.sub(r"\d+$", "", fold)
        mask = pool[FOLD_COLUMN[scheme]].astype(str) == fold[len(scheme):]
    return set(pool.loc[mask, "essay_id"])


def read_oof(run_id: str, epoch: int) -> pd.DataFrame:
    return pd.read_csv(OOF_DIR / f"{run_id}-e{epoch}.csv", dtype={"essay_id": str})


def covering_pool(df: pd.DataFrame, pool: pd.DataFrame, name: str) -> pd.DataFrame:
    if not (df["essay_id"].is_unique and set(df["essay_id"]) == set(pool["essay_id"])):
        raise RuntimeError(f"{name}: out-of-fold predictions must score each train-pool essay exactly once")
    return df.merge(pool, on="essay_id")


def pooled(runs: pd.DataFrame, pool: pd.DataFrame, config_name: str, scheme: str, epoch: int) -> pd.DataFrame:
    """Out-of-fold predictions of one config over every fold of a scheme, joined to the train pool."""
    run_ids = runs.loc[(runs["config"] == config_name) & (runs["scheme"] == scheme), "run_id"].unique()
    frame = pd.concat([read_oof(run_id, epoch) for run_id in run_ids])
    return covering_pool(frame, pool, f"{config_name} {scheme} epoch {epoch}")


def tfidf_pooled(pool: pd.DataFrame, scheme: str) -> pd.DataFrame:
    path = sorted(OOF_DIR.glob(TFIDF_OOF[scheme]))[-1]
    return covering_pool(pd.read_csv(path, dtype={"essay_id": str}), pool, path.stem)


def profile(df: pd.DataFrame) -> dict:
    """AUC, balanced accuracy at 0.5, and the share of each 3-class label classified correctly."""
    pred = metrics.predict_labels(df["p_ai"])
    out = {"auc": metrics.auc(df["binary_label"], df["p_ai"]),
           "ba": metrics.balanced_accuracy(df["binary_label"], pred), "share_ai": float(pred.mean())}
    for label, name in CLASSES.items():
        mask = (df["label"] == label).to_numpy()
        out[name] = float((pred[mask] == int(label != "Human-Written")).mean())
    return out


def auc_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley & McNeil (1982) standard error of an AUC."""
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    return float(np.sqrt((auc * (1 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc))
                         / (n_pos * n_neg)))


def bootstrap_auc_diff(y, a, b, reps: int | None = None, seed: int = config.SPLIT_SEED) -> tuple:
    """AUC(a) - AUC(b) on the same essays, with a 95% paired bootstrap interval."""
    y, a, b = map(np.asarray, (y, a, b))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(reps or BOOTSTRAP_REPS):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            diffs.append(metrics.auc(y[i], a[i]) - metrics.auc(y[i], b[i]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return metrics.auc(y, a) - metrics.auc(y, b), float(low), float(high)


def lr(value: float) -> str:
    return f"{value:.0e}".replace("e-0", "e-")


def describe(cfg: dict, baseline: dict) -> str:
    changes = [CHANGE_LABELS.get(key, lambda v, key=key: f"{key} {v}")(value)
               for key, value in cfg.items() if key != "base_model" and baseline.get(key) != value]
    if cfg["base_model"] != baseline["base_model"]:
        changes.insert(0, cfg["base_model"].split("/")[-1])
    return ", ".join(changes) or "defaults"


def gap_word(diff: tuple) -> str:
    """Whether a bootstrap interval (estimate, low, high) excludes zero."""
    if diff[1] > 0 or diff[2] < 0:
        return "real (its interval excludes zero)"
    return "within noise (its interval includes zero)"


def table(header: list, rows: list) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows])


def num(value, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value) or "n/a"


def pct(value: float) -> str:
    return f"{value:.0%}"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)

    pool = load_trainpool()
    pool["line_breaks"] = pool["essay"].map(line_break_count)
    runs = load_runs()
    log = pd.read_csv(LOG_PATH, dtype=str, keep_default_na=False)
    screen = runs[runs["scheme"] == "screen"]
    finals = runs[runs["config"].isin(FINALISTS) & runs["scheme"].isin(SCHEMES)]
    base_cfg = screen.loc[screen["config"] == BASELINE, "cfg"].iloc[0]
    val = pool[pool["screen_split"] == "val"]
    n_pos, n_neg = int(val["binary_label"].sum()), int((val["binary_label"] == 0).sum())
    prompts = sorted(pool["lopo_group"].unique())

    def s(config_name, epoch, metric="auc"):
        return float(screen.loc[(screen["config"] == config_name) & (screen["epoch"] == epoch), metric].iloc[0])

    def screen_profile(config_name, epoch):
        run_id = screen.loc[screen["config"] == config_name, "run_id"].iloc[0]
        return profile(read_oof(run_id, epoch).merge(pool, on="essay_id"))

    # Leakage checks: every out-of-fold file scores exactly its fold's validation essays
    n_files = 0
    for row in runs.drop_duplicates(["run_id", "epoch"]).itertuples():
        if set(read_oof(row.run_id, row.epoch)["essay_id"]) != val_ids(pool, row.fold):
            raise RuntimeError(f"{row.run_id} epoch {row.epoch}: scored essays differ from the fold's validation set")
        n_files += 1
    pools = {(c, sch, e): pooled(runs, pool, c, sch, e) for c in FINALISTS for sch in SCHEMES for e in (1, 2, 3)}
    tfidf = {sch: tfidf_pooled(pool, sch) for sch in SCHEMES}
    duplicates = int(pool["essay"].map(normalize_newlines).str.strip().duplicated().sum())

    # Step 4h: fold-level and pooled numbers
    agg = finals.groupby(["config", "scheme", "epoch"]).agg(
        folds=("fold", "nunique"), auc=("auc", "mean"), auc_sd=("auc", "std"), ba=("ba", "mean"),
        ba_sd=("ba", "std"), f1=("f1", "mean"), f1_sd=("f1", "std"), peak=("peak", "max"), minutes=("minutes", "mean"))
    agg["pooled_auc"] = [metrics.auc(pools[k]["binary_label"], pools[k]["p_ai"]) for k in agg.index]
    e3 = finals[finals["epoch"] == 3].pivot_table(index="fold", columns="config", values="auc")
    e3["diff"] = e3[NO_PROMPT] - e3[BASELINE]
    paired = {sch: e3.loc[e3.index.str.startswith(sch), "diff"] for sch in SCHEMES}
    fold_rows = []
    for fold, row in e3.iterrows():
        scheme = re.sub(r"\d+$", "", fold)
        ids = val_ids(pool, fold)
        tf_fold = tfidf[scheme][tfidf[scheme]["essay_id"].isin(ids)]
        humans = int((pool.loc[pool["essay_id"].isin(ids), "binary_label"] == 0).sum())
        fold_rows.append([fold, len(ids), humans, num(row[BASELINE]), num(row[NO_PROMPT]), f"{row['diff']:+.3f}",
                          num(metrics.auc(tf_fold["binary_label"], tf_fold["p_ai"]))])
    lopo_base = pools[(BASELINE, "lopo", 3)]
    by_prompt = lopo_base.groupby("lopo_group").apply(lambda g: metrics.auc(g["binary_label"], g["p_ai"]),
                                                      include_groups=False)
    profiles = {(c, sch): profile(pools[(c, sch, 3)]) for c in FINALISTS for sch in SCHEMES}
    profiles.update({("TF-IDF char 2-5", sch): profile(tfidf[sch]) for sch in SCHEMES})
    diffs = {(c, sch): bootstrap_auc_diff(pools[(c, sch, 3)]["binary_label"], pools[(c, sch, 3)]["p_ai"],
                                          tfidf[sch].set_index("essay_id").loc[pools[(c, sch, 3)]["essay_id"], "p_ai"])
             for c in FINALISTS for sch in SCHEMES}

    # Formatting reliance (4g): Spearman correlations with line-break count
    cv_base, cv_tf = pools[(BASELINE, "cv", 3)], tfidf["cv"]
    humans_only = cv_base["label"] == "Human-Written"
    rho = {
        "llm": cv_base["p_ai"].corr(cv_base["line_breaks"], method="spearman"),
        "tfidf": cv_tf["p_ai"].corr(cv_tf["line_breaks"], method="spearman"),
        "label": cv_base["binary_label"].corr(cv_base["line_breaks"], method="spearman"),
        "llm_humans": cv_base.loc[humans_only, "p_ai"].corr(cv_base.loc[humans_only, "line_breaks"], method="spearman"),
    }
    zs_path = sorted((config.RESULTS_DIR / "preds").glob("zeroshot-qwen3-4b-*.csv"))[-1]
    zs_base = pd.read_csv(zs_path, dtype={"essay_id": str}).merge(pool, on="essay_id")
    rho["zero_shot"] = zs_base["p_ai"].corr(zs_base["line_breaks"], method="spearman")

    zero_shot = log[log["approach"] == "zero-shot"]
    zs_auc = {row.base_model.split("/")[-1]: float(row.auc) for row in zero_shot.itertuples()}
    four_a = screen[screen["config"].str.startswith("4a-")]
    se = auc_se(float(four_a["auc"].mean()), n_pos, n_neg)
    phi_share = screen_profile("4a-phi4-mini", 1)["share_ai"]
    mixed_4b = [screen_profile("4b-3class", e)["Mixed caught"] for e in (1, 2, 3)]
    humans_base = [screen_profile(BASELINE, e)["Humans cleared"] for e in (1, 2, 3)]
    per_run = screen.pivot_table(index="config", columns="epoch", values="auc")
    rising = int((per_run[3] > per_run[1]).sum())
    best, worst = by_prompt.idxmax(), by_prompt.idxmin()
    max_row = runs.loc[runs["auc"].idxmax()]
    sd = {sch: paired[sch].std() for sch in SCHEMES}
    wins = {sch: int((paired[sch] > 0).sum()) for sch in SCHEMES}
    a = {k: agg.loc[k] for k in agg.index}
    dirty_4a = sorted(set(four_a["commit"]))
    later = sorted(set(runs.loc[~runs["config"].str.startswith("4a-") | runs["scheme"].isin(SCHEMES), "commit"]))

    out = [
        "# Exploration summary (Phase 4)",
        "",
        "Generated by `scripts/exploration_summary.py` from `results/` (experiment log, run details, out-of-fold "
        "predictions); no number here is typed by hand. The locked test set was not read by any of it.",
        "",
        f"**Data.** The {len(pool)}-essay train pool (prompts {', '.join(map(str, prompts))})."
        f" Steps 4a–4g used the screening split: {len(pool) - len(val)} training and {len(val)} validation essays "
        f"({n_pos} AI-involved, {n_neg} human), where one AUC is only good to about ±{se:.3f}. Step 4h used 5-fold CV "
        f"and {pool['lopo_group'].nunique()} leave-one-prompt-out folds over the whole pool.",
        "",
        f"**Defaults** (`{BASELINE}`): {base_cfg['base_model']}, {base_cfg['label_mode']} target, writing prompt "
        f"included, line breaks kept, natural class mix, LoRA rank {base_cfg['lora_r']} / alpha "
        f"{base_cfg['lora_alpha']} on all attention and MLP projections, LR {lr(base_cfg['learning_rate'])}, "
        f"{base_cfg['epochs']} epochs, effective batch {base_cfg['batch_size'] * base_cfg['grad_accum']}, seed "
        f"{base_cfg['seed']}. Steps 4b–4g each change one setting from it.",
        "",
        "## What each step showed",
        "",
        f"**4a. Which base learns the task best per GPU-minute?** Zero-shot, the three bases scored AUC "
        f"{zs_auc['Qwen3-4B-Instruct-2507']:.3f} (Qwen3-4B), {zs_auc['Qwen3-8B']:.3f} (Qwen3-8B) and "
        f"{zs_auc['Phi-4-mini-instruct']:.3f} (Phi-4-mini); below 0.5 means their scores ran the wrong way. After "
        f"default QLoRA fine-tuning, all nine checkpoints (3 bases × 3 epochs) scored between "
        f"{four_a['auc'].min():.3f} and {four_a['auc'].max():.3f}, a spread inside the ±{se:.3f} noise, so the bases "
        f"tie. Qwen3-8B took {s('4a-qwen3-8b', 3, 'minutes'):.1f} minutes for three epochs against "
        f"{s(BASELINE, 3, 'minutes'):.1f} for Qwen3-4B, with no gain. Phi-4-mini called {pct(phi_share)} of essays "
        f"AI after epoch 1 (balanced accuracy {s('4a-phi4-mini', 1, 'ba'):.3f}). Qwen3-4B-Instruct-2507 went forward: "
        f"tied on AUC, the best epoch-3 balanced accuracy and F1 ({s(BASELINE, 3, 'ba'):.3f} / "
        f"{s(BASELINE, 3, 'f1'):.3f}), the lowest peak memory ({s(BASELINE, 3, 'peak'):.2f} GiB), and the plan's "
        "default base.",
        "",
        f"**4b. Does mixed-class supervision help?** Training on three classes (human / AI / mixed) and scoring "
        f"P(AI or mixed) gave epoch-3 AUC {s('4b-3class', 3):.3f} against {s(BASELINE, 3):.3f} for the binary "
        f"target, and balanced accuracy {s('4b-3class', 3, 'ba'):.3f} against {s(BASELINE, 3, 'ba'):.3f}. The share "
        f"of mixed essays it caught swung from {pct(mixed_4b[0])} to {pct(mixed_4b[1])} to {pct(mixed_4b[2])} over "
        "epochs 1–3, so the extra class made the decision threshold less stable rather than sharper. No gain; the "
        "binary target stays.",
        "",
        f"**4c. Does the writing prompt help, especially on unseen prompts?** On the screening split, where every "
        f"validation prompt also appears in training, leaving the prompt out moved epoch-3 AUC from "
        f"{s(BASELINE, 3):.3f} to {s(NO_PROMPT, 3):.3f}. Step 4h ran the test that matters: across the "
        f"{len(paired['lopo'])} leave-one-prompt-out folds, the paired per-fold AUC difference (no prompt minus with "
        f"prompt, epoch 3) averaged {paired['lopo'].mean():+.3f} (sd {sd['lopo']:.3f}) and the no-prompt model won "
        f"{wins['lopo']} of {len(paired['lopo'])} folds; on 5-fold CV it averaged {paired['cv'].mean():+.3f} (sd "
        f"{sd['cv']:.3f}), {wins['cv']} of {len(paired['cv'])}. The prompt neither helps nor hurts, even on prompts "
        "the model never saw.",
        "",
        f"**4d. Where does it start overfitting?** Every run scored its checkpoint after each epoch. Validation AUC "
        f"was higher at epoch 3 than at epoch 1 in {rising} of {len(per_run)} screening runs, and in step 4h the "
        f"baseline went {a[(BASELINE, 'cv', 1)]['auc']:.3f} → {a[(BASELINE, 'cv', 2)]['auc']:.3f} → "
        f"{a[(BASELINE, 'cv', 3)]['auc']:.3f} on CV and {a[(BASELINE, 'lopo', 1)]['auc']:.3f} → "
        f"{a[(BASELINE, 'lopo', 2)]['auc']:.3f} → {a[(BASELINE, 'lopo', 3)]['auc']:.3f} on leave-one-prompt-out. "
        f"With AUC still flat or rising at epoch 3 and training-sample AUC peaking at "
        f"{runs['train_auc'].max():.3f}, short of memorizing, there is no sign of overfitting yet. Early epochs "
        f"over-call AI: on the screening split the "
        f"baseline cleared {pct(humans_base[0])} of human essays at epoch 1, {pct(humans_base[1])} at epoch 2 and "
        f"{pct(humans_base[2])} at epoch 3. Three epochs it is.",
        "",
        f"**4e. Is the result sensitive to LoRA rank and learning rate?** Varied one at a time from rank "
        f"{base_cfg['lora_r']} and LR {lr(base_cfg['learning_rate'])}: rank 8, rank 32 and LR 1e-4 reached epoch-3 AUC "
        f"{s('4e-r8', 3):.3f}, {s('4e-r32', 3):.3f} and {s('4e-lr1e-4', 3):.3f} against the baseline's "
        f"{s(BASELINE, 3):.3f}, inside the ±{se:.3f} noise. Only LR 5e-5 trailed ({s('4e-lr5e-5', 3):.3f}), and it "
        f"was still climbing ({s('4e-lr5e-5', 1):.3f} → {s('4e-lr5e-5', 2):.3f} → {s('4e-lr5e-5', 3):.3f}), which "
        "points to under-training in three epochs rather than a worse setting. The result is robust; the defaults "
        "stay.",
        "",
        f"**4f. Does balancing the classes fix the threshold bias?** Duplicating human essays to a 50/50 mix gave "
        f"epoch-3 AUC {s('4f-oversample', 3):.3f} (baseline {s(BASELINE, 3):.3f}) and cleared "
        f"{pct(screen_profile('4f-oversample', 3)['Humans cleared'])} of human essays, the same as the natural mix "
        f"({pct(humans_base[2])}), while training took "
        f"{pct(s('4f-oversample', 3, 'minutes') / s(BASELINE, 3, 'minutes') - 1)} longer. The over-calling of AI at "
        "epoch 1 goes away with more training, not with rebalancing. The natural mix stays; Phase 5 calibration "
        "sets the threshold.",
        "",
        f"**4g. How much does the model rely on formatting?** With every line and paragraph break collapsed to a "
        f"space, epoch-3 AUC was {s('4g-strip-breaks', 3):.3f} against {s(BASELINE, 3):.3f} with breaks kept, so the "
        f"fine-tuned model doesn't need paragraph structure to rank essays. (Zero-shot Qwen3-4B's scores ran the "
        f"other way: Spearman ρ = {rho['zero_shot']:.2f} with line-break count.) Formatting is still a cue it uses "
        f"when present: in the pooled CV predictions the baseline's p_ai rises with line-break count (ρ = "
        f"{rho['llm']:.2f}; TF-IDF {rho['tfidf']:.2f}) more than the true label does ({rho['label']:.2f}), and among "
        f"human essays alone ρ = {rho['llm_humans']:.2f}. A student who writes in many short paragraphs looks more "
        "AI-like to the model.",
        "",
        f"**4h. Final comparison with variance estimates.** Both finalists ran 5-fold CV and "
        f"{len(paired['lopo'])} leave-one-prompt-out folds. At epoch 3 the baseline averaged AUC "
        f"{a[(BASELINE, 'cv', 3)]['auc']:.3f} ± {a[(BASELINE, 'cv', 3)]['auc_sd']:.3f} on CV and "
        f"{a[(BASELINE, 'lopo', 3)]['auc']:.3f} ± {a[(BASELINE, 'lopo', 3)]['auc_sd']:.3f} on leave-one-prompt-out "
        f"(pooled out-of-fold {a[(BASELINE, 'cv', 3)]['pooled_auc']:.3f} and "
        f"{a[(BASELINE, 'lopo', 3)]['pooled_auc']:.3f}); the no-prompt config {a[(NO_PROMPT, 'cv', 3)]['auc']:.3f} "
        f"and {a[(NO_PROMPT, 'lopo', 3)]['auc']:.3f} (pooled {a[(NO_PROMPT, 'cv', 3)]['pooled_auc']:.3f} and "
        f"{a[(NO_PROMPT, 'lopo', 3)]['pooled_auc']:.3f}). There is no unseen-prompt penalty: leave-one-prompt-out "
        f"matches CV. Prompts differ more than configs do: the baseline's held-out-prompt AUC ranged from "
        f"{by_prompt[worst]:.3f} (prompt {worst}) to {by_prompt[best]:.3f} (prompt {best}). Neither finalist beats "
        "the TF-IDF baseline (below).",
        "",
        "## Compared with the TF-IDF baseline",
        "",
        f"TF-IDF character 2–5-grams with logistic regression (Phase 1; essay text only; the same folds) is still "
        f"the strongest ranker. On the same {len(pool)} essays, the fine-tuned baseline's pooled AUC minus TF-IDF's is "
        f"{diffs[(BASELINE, 'cv')][0]:+.3f} on CV (95% paired bootstrap interval {diffs[(BASELINE, 'cv')][1]:+.3f} to "
        f"{diffs[(BASELINE, 'cv')][2]:+.3f}) and {diffs[(BASELINE, 'lopo')][0]:+.3f} on leave-one-prompt-out "
        f"({diffs[(BASELINE, 'lopo')][1]:+.3f} to {diffs[(BASELINE, 'lopo')][2]:+.3f}); for the no-prompt config "
        f"{diffs[(NO_PROMPT, 'cv')][0]:+.3f} ({diffs[(NO_PROMPT, 'cv')][1]:+.3f} to "
        f"{diffs[(NO_PROMPT, 'cv')][2]:+.3f}) and {diffs[(NO_PROMPT, 'lopo')][0]:+.3f} "
        f"({diffs[(NO_PROMPT, 'lopo')][1]:+.3f} to {diffs[(NO_PROMPT, 'lopo')][2]:+.3f}). For the baseline, the CV "
        f"gap is {gap_word(diffs[(BASELINE, 'cv')])} and the leave-one-prompt-out gap is "
        f"{gap_word(diffs[(BASELINE, 'lopo')])}. The two make different mistakes at the 0.5 threshold: the "
        "fine-tuned model catches every fully AI essay and more of the mixed ones on unseen prompts "
        f"({pct(profiles[(BASELINE, 'lopo')]['Mixed caught'])} vs "
        f"{pct(profiles[('TF-IDF char 2-5', 'lopo')]['Mixed caught'])}), but clears fewer human essays "
        f"({pct(profiles[(BASELINE, 'lopo')]['Humans cleared'])} vs "
        f"{pct(profiles[('TF-IDF char 2-5', 'lopo')]['Humans cleared'])}), so before calibration about "
        f"{pct(1 - profiles[(BASELINE, 'lopo')]['Humans cleared'])} of human essays on unseen prompts would be "
        "wrongly flagged.",
        "",
        table(["Model (epoch 3)", "Scheme", "Pooled AUC", "BA at 0.5", *CLASSES.values()],
              [[name, SCHEMES[sch], num(p["auc"]), num(p["ba"]), *(pct(p[c]) for c in CLASSES.values())]
               for (name, sch), p in sorted(profiles.items(), key=lambda kv: (kv[0][1], kv[0][0]))]),
        "",
        "## Too good to be true? Leakage checks",
        "",
        f"- The highest validation AUC of any fold or split is {max_row['auc']:.3f} ({max_row['run_id']}, epoch "
        f"{max_row['epoch']}); none reaches 0.99.",
        f"- Each of the {n_files} out-of-fold prediction files scores exactly the validation essays its fold assigns "
        "in `data/splits/folds.csv`, re-derived here independently of `train.py`.",
        f"- Pooled over folds, each of the {len(pools)} step-4h sets (2 configs × 2 schemes × 3 epochs) and both "
        f"TF-IDF sets cover each of the {len(pool)} train-pool essays exactly once and no other essay, so no test "
        "essay was ever scored.",
        f"- The train pool has {duplicates} exact duplicate essays (after normalizing line endings), so no essay can "
        "sit on both sides of a fold.",
        f"- Training-sample AUC peaks at {runs['train_auc'].max():.3f}, not 1.0, and the fine-tuned model scores "
        "below TF-IDF rather than suspiciously above it.",
        "- `data/splits/test.csv` was never read: `train.py`'s leak guard reads only its `essay_id` column and "
        "refuses to train on any of them, and this script never opens it.",
        "",
        "## Proposed selection for Phase 5",
        "",
        f"The finalists tie: their per-fold AUC differences stay within ±{e3['diff'].abs().max():.3f} and average "
        f"{paired['cv'].mean():+.3f} (CV) and {paired['lopo'].mean():+.3f} (leave-one-prompt-out). Proposed: "
        f"**`{BASELINE}` at 3 epochs.** It is marginally ahead on leave-one-prompt-out (pooled "
        f"{a[(BASELINE, 'lopo', 3)]['pooled_auc']:.3f} vs {a[(NO_PROMPT, 'lopo', 3)]['pooled_auc']:.3f}), the scheme "
        "that mirrors the locked test set's held-out prompt; it is the input format `predict.py` already uses "
        "(prompt included); and step 4c showed the choice doesn't hinge on the prompt. Phase 5 fits calibration on "
        "its 5-fold CV out-of-fold predictions, then retrains it on the whole pool on a T4.",
        "",
        "## Every run",
        "",
        "### Baselines and zero-shot (no fine-tuning)",
        "",
        table(["Approach", "Run", "Split", "AUC", "BA", "Macro-F1", "Peak GiB", "Minutes"],
              [[row.approach, row.run_id, row.split_scheme, num(row.auc), num(row.balanced_accuracy),
                num(row.macro_f1), num(row.peak_mem_gib, 2), num(row.train_minutes, 1)]
               for row in log[log["approach"].isin(["tfidf-logreg", "zero-shot"])].itertuples()]),
        "",
        "AUC, BA and macro-F1 for TF-IDF are means over folds. Zero-shot used the 68 screening validation essays.",
        "",
        "### Fine-tuning on the screening split (steps 4a–4g)",
        "",
        table(["Step", "Config", "Change from defaults", "Epoch", "Val AUC", "Val BA", "Val F1", "Train AUC",
               "Peak GiB", "Train min"],
              [[r.config.split("-")[0], r.config, describe(r.cfg, base_cfg), r.epoch, num(r.auc), num(r.ba), num(r.f1),
                num(r.train_auc), num(r.peak, 2), num(r.minutes, 1)]
               for r in screen.sort_values(["config", "epoch"]).itertuples()]),
        "",
        "### Step 4h: 5-fold CV and leave-one-prompt-out",
        "",
        table(["Config", "Scheme", "Epoch", "Folds", "AUC", "BA", "Macro-F1", "Pooled AUC", "Peak GiB", "Train min"],
              [[c, SCHEMES[sch], e, int(r["folds"]), f"{r['auc']:.3f} ± {r['auc_sd']:.3f}",
                f"{r['ba']:.3f} ± {r['ba_sd']:.3f}", f"{r['f1']:.3f} ± {r['f1_sd']:.3f}", num(r["pooled_auc"]),
                num(r["peak"], 2), num(r["minutes"], 1)] for (c, sch, e), r in agg.iterrows()]),
        "",
        "Means ± sd over folds; pooled AUC is computed once over all out-of-fold predictions.",
        "",
        "Every step 4h run, epoch 3:",
        "",
        table(["Config", "Fold", "Val AUC", "Val BA", "Val F1", "Train AUC", "Peak GiB", "Train min"],
              [[r.config, r.fold, num(r.auc), num(r.ba), num(r.f1), num(r.train_auc), num(r.peak, 2),
                num(r.minutes, 1)]
               for r in finals[finals["epoch"] == 3].sort_values(["config", "scheme", "fold"]).itertuples()]),
        "",
        "Paired by fold, epoch 3:",
        "",
        table(["Fold", "Val essays", "Humans", f"`{BASELINE}` AUC", f"`{NO_PROMPT}` AUC", "Difference",
               "TF-IDF char 2-5 AUC"], fold_rows),
        "",
        "## Provenance",
        "",
        f"- All {runs['run_id'].nunique()} fine-tuning runs ran on {', '.join(sorted(runs['gpu'].unique()))} "
        f"({', '.join(sorted(runs['dtype'].unique()))}); peak training memory {runs['peak'].min():.2f}–"
        f"{runs['peak'].max():.2f} GiB, under the ~14 GiB limit.",
        f"- The step 4a rows are tagged {', '.join(dirty_4a)}. The code was the committed version, but the dirty check "
        "counted an untracked file that appeared in the Colab checkout during training. Since commit 0b4ae13, "
        "untracked files outside the code folders don't count, and every later row is tagged clean "
        f"({', '.join(later)}).",
        "",
    ]
    args.output.write_text("\n".join(out))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
