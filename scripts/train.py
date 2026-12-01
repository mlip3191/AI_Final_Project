"""QLoRA fine-tuning with Unsloth (docs/PLAN.md Phase 4). Never trains, tunes or selects on test.csv.

    python scripts/train.py --config configs/4a-qwen3-4b.yaml --fold screen

--fold picks training and validation rows inside the train pool: screen (the 80/20 screening split), cv0..cv4
(5-fold CV), lopo<prompt_id> (leave one prompt out), or all (the whole train pool, no validation rows).

Training inputs are built with predict.py's own fit_input and tokenizer, so the model trains on exactly the
string predict.py feeds it, and the loss covers only the answer-letter token that predict.py reads. Each
epoch's adapter is saved to checkpoints/<run_id>/epoch_<n>/ and then scored in a fresh process by
scripts/score_checkpoints.py (predict.py's loading and scoring code, without Unsloth's patches) on the
validation rows and on a sample of training rows.

Results: one row per epoch in results/experiments.csv, detail and the loss curve in results/runs/<run_id>.json,
validation predictions in results/oof/<run_id>-e<n>.csv. --smoke runs a tiny version for a pipeline check and
writes only under checkpoints/.
"""
import argparse
import gc
import json
import math
import re
import subprocess
import sys
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict  # noqa: E402
from src import config, experiment_log, metrics  # noqa: E402
from src.data import load_trainpool  # noqa: E402

CHECKPOINTS_DIR = config.REPO_ROOT / "checkpoints"
SCORE_SCRIPT = Path(__file__).resolve().parent / "score_checkpoints.py"
IDENTITY = {"a": 1.0, "b": 0.0}  # no calibration during exploration; Phase 5 fits it on CV predictions
SMOKE_ROWS = {"train": 16, "val": 8, "train_eval": 8}

DEFAULTS = {
    "base_model": predict.DEFAULT_BASE_MODEL,
    "label_mode": "binary",
    "include_prompt": True,
    "strip_linebreaks": False,
    "oversample_humans": False,
    "max_seq_length": 2048,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.0,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "learning_rate": 2.0e-4,
    "epochs": 3,
    "batch_size": 2,
    "grad_accum": 8,
    "warmup_ratio": 0.05,
    "scheduler": "cosine",
    "weight_decay": 0.01,
    "seed": 3407,
    "eval_batch_size": 4,
    "train_eval_rows": 68,
}


def log(message: str) -> None:
    print(f"[train] {message}", flush=True)


def load_config(path) -> dict:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"{path}: unknown config keys {sorted(unknown)}")
    cfg = {**DEFAULTS, **raw}
    if cfg["base_model"] not in predict.BASE_REVISIONS:
        raise ValueError(f"{path}: pin a revision for {cfg['base_model']} in predict.BASE_REVISIONS first")
    if cfg["label_mode"] not in predict.LETTERS:
        raise ValueError(f"{path}: label_mode must be one of {sorted(predict.LETTERS)}")
    return cfg


def input_format(cfg: dict) -> dict:
    return {key: cfg[key] for key in ("label_mode", "include_prompt", "strip_linebreaks")}


def split_fold(pool: pd.DataFrame, fold: str):
    """(train rows, validation rows) of the train pool for a fold name."""
    if fold == "screen":
        val = pool["screen_split"] == "val"
    elif fold == "all":
        val = pd.Series(False, index=pool.index)
    elif re.fullmatch(r"cv[0-4]", fold):
        val = pool["cv_fold"] == int(fold[2:])
    elif re.fullmatch(r"lopo\d+", fold) and fold[4:] in set(pool["lopo_group"].astype(str)):
        val = pool["lopo_group"].astype(str) == fold[4:]
    else:
        raise ValueError(f"unknown fold {fold!r}: use screen, all, cv0..cv4, or lopo<prompt_id> of a train-pool prompt")
    return pool[~val].reset_index(drop=True), pool[val].reset_index(drop=True)


def check_no_test_leak(*frames) -> None:
    """Refuse to train if any locked test essay is present. Reads only test.csv's essay_id column."""
    test_ids = set(pd.read_csv(config.TEST_CSV, usecols=["essay_id"], dtype=str)["essay_id"])
    leaked = set().union(*(test_ids & set(frame["essay_id"]) for frame in frames))
    if leaked:
        raise RuntimeError(f"{len(leaked)} test essays found in the training or validation data; refusing to train")


def sample_by_class(rows: pd.DataFrame, n: int, seed: int, balanced: bool = False) -> pd.DataFrame:
    """About n rows, keeping both binary classes: proportional to the class mix, or n/2 each if balanced."""
    if len(rows) == 0 or n >= len(rows):
        return rows.reset_index(drop=True)
    groups = [group for _, group in rows.groupby("binary_label")]
    if balanced:
        sample = pd.concat([g.sample(n=min(n // 2, len(g)), random_state=seed) for g in groups])
    else:
        sample = pd.concat([g.sample(frac=n / len(rows), random_state=seed) for g in groups])
    return sample.reset_index(drop=True)


def oversample_humans(train: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Duplicate randomly chosen human essays until the two binary classes are the same size."""
    humans = train[train["binary_label"] == 0]
    n_extra = int((train["binary_label"] == 1).sum()) - len(humans)
    if n_extra <= 0:
        return train
    return pd.concat([train, humans.sample(n=n_extra, replace=True, random_state=seed)], ignore_index=True)


def answer_index(row, label_mode: str) -> int:
    """Index into predict.LETTERS: binary A=human, B=AI-involved; 3class A=human, B=AI-written, C=mixed."""
    return int(row.binary_label) if label_mode == "binary" else config.LABELS.index(row.label)


def build_examples(tokenizer, rows: pd.DataFrame, cfg: dict) -> list:
    """Token ids of predict.py's exact input followed by the answer letter; the loss sees only that letter."""
    fmt = input_format(cfg)
    letter_ids = predict.answer_token_ids(tokenizer, cfg["label_mode"])
    examples = []
    for row in rows.itertuples(index=False):
        text, _, _ = predict.fit_input(tokenizer, row.prompt, row.essay, cfg["max_seq_length"] - 1, **fmt)
        prefix = tokenizer(text, add_special_tokens=False)["input_ids"]
        answer = letter_ids[answer_index(row, cfg["label_mode"])]
        examples.append({
            "input_ids": prefix + [answer],
            "attention_mask": [1] * (len(prefix) + 1),
            "labels": [-100] * len(prefix) + [answer],
        })
    return examples


def collate(batch: list, pad_id: int) -> dict:
    """Right-pad a batch; padded positions are masked from attention and loss."""
    import torch

    width = max(len(example["input_ids"]) for example in batch)

    def pad(key, value):
        return torch.tensor([example[key] + [value] * (width - len(example[key])) for example in batch])

    return {"input_ids": pad("input_ids", pad_id), "attention_mask": pad("attention_mask", 0), "labels": pad("labels", -100)}


def fix_adapter_config(adapter_dir: Path, base_model: str) -> bool:
    """Make adapter_config.json name the original base repo (Unsloth may record its own mirror). True if rewritten."""
    path = Path(adapter_dir) / "adapter_config.json"
    adapter_config = json.loads(path.read_text())
    if adapter_config.get("base_model_name_or_path") == base_model:
        return False
    log(f"adapter_config.json named {adapter_config.get('base_model_name_or_path')!r}; rewriting to {base_model!r}")
    adapter_config["base_model_name_or_path"] = base_model
    path.write_text(json.dumps(adapter_config, indent=2) + "\n")
    return True


def train_adapter(cfg: dict, train_rows: pd.DataFrame, run_dir: Path) -> dict:
    """Fine-tune with Unsloth QLoRA, saving the adapter after every epoch. Returns training facts."""
    import unsloth  # noqa: F401  (Unsloth must be imported before transformers)
    import torch
    if not torch.cuda.is_available():  # Unsloth would fall back to CPU and fail later
        sys.exit("No CUDA GPU: in Colab, Runtime → Change runtime type → T4 GPU")
    from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
    from unsloth import FastLanguageModel, is_bfloat16_supported

    base_model, revision = cfg["base_model"], predict.BASE_REVISIONS[cfg["base_model"]]
    # predict.py's tokenizer, not Unsloth's, so training ids match inference ids exactly
    tokenizer = AutoTokenizer.from_pretrained(base_model, revision=revision)
    examples = build_examples(tokenizer, train_rows, cfg)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    torch.cuda.reset_peak_memory_stats()
    model, _ = FastLanguageModel.from_pretrained(
        model_name=base_model,
        revision=revision,
        use_exact_model_name=True,  # load the original repo at the pinned commit, never an unsloth/* mirror
        max_seq_length=cfg["max_seq_length"],
        dtype=None,  # fp16 on T4, bf16 where supported
        load_in_4bit=True,
        offload_embedding=False,  # no CPU offloading (exam rule)
        use_gradient_checkpointing=True,  # standard checkpointing; "unsloth" mode offloads activations to CPU RAM
        random_state=cfg["seed"],
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["target_modules"],
        bias="none",
        use_gradient_checkpointing=True,
        random_state=cfg["seed"],
    )

    steps_per_epoch = math.ceil(len(examples) / (cfg["batch_size"] * cfg["grad_accum"]))
    bf16 = is_bfloat16_supported()
    args = TrainingArguments(
        output_dir=str(run_dir / "trainer"),
        per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        num_train_epochs=cfg["epochs"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["scheduler"],
        warmup_steps=max(1, round(cfg["warmup_ratio"] * steps_per_epoch * cfg["epochs"])),
        weight_decay=cfg["weight_decay"],
        optim="adamw_8bit",
        fp16=not bf16,
        bf16=bf16,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        remove_unused_columns=False,
    )

    epochs_saved = []
    start = time.perf_counter()

    class SaveEachEpoch(TrainerCallback):
        def on_epoch_end(self, args, state, control, model=None, **kwargs):
            epoch = int(round(state.epoch))
            path = run_dir / f"epoch_{epoch}"
            model.save_pretrained(str(path))
            rewrote = fix_adapter_config(path, base_model)
            epochs_saved.append({
                "epoch": epoch,
                "path": str(path),
                "train_minutes": (time.perf_counter() - start) / 60,
                "peak_mem_gib": torch.cuda.max_memory_reserved() / 2**30,
                "adapter_config_rewritten": rewrote,
            })
            log(f"saved epoch {epoch} adapter to {path}")

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=examples,
        data_collator=partial(collate, pad_id=pad_id),
        callbacks=[SaveEachEpoch()],
    )
    trainer.train()
    facts = {
        "train_minutes": (time.perf_counter() - start) / 60,
        "peak_train_mem_gib": torch.cuda.max_memory_reserved() / 2**30,
        "gpu": torch.cuda.get_device_name(0),
        "compute_dtype": "bf16" if bf16 else "fp16",
        "n_train_examples": len(examples),
        "steps_per_epoch": steps_per_epoch,
        "epochs_saved": epochs_saved,
        "loss_history": [entry for entry in trainer.state.log_history if "loss" in entry],
        "versions": {name: __import__(name).__version__ for name in ("unsloth", "torch", "transformers", "peft")},
    }
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return facts


def score_epochs(cfg: dict, eval_rows: pd.DataFrame, adapters: list, run_dir: Path) -> tuple:
    """Run score_checkpoints.py in a fresh process; returns (scores DataFrame, meta dict)."""
    eval_csv, scores_csv = run_dir / "eval_input.csv", run_dir / "eval_scores.csv"
    eval_rows[["essay_id", "prompt", "essay"]].to_csv(eval_csv, index=False)
    command = [
        sys.executable, str(SCORE_SCRIPT),
        "--base-model", cfg["base_model"], "--revision", predict.BASE_REVISIONS[cfg["base_model"]],
        "--input", str(eval_csv), "--output", str(scores_csv),
        "--label-mode", cfg["label_mode"], "--batch-size", str(cfg["eval_batch_size"]),
        "--max-length", str(cfg["max_seq_length"]),
        *(["--no-prompt"] if not cfg["include_prompt"] else []),
        *(["--strip-linebreaks"] if cfg["strip_linebreaks"] else []),
        "--adapters", *adapters,
    ]
    subprocess.run(command, check=True, cwd=config.REPO_ROOT)
    scores = pd.read_csv(scores_csv, dtype={"essay_id": str})
    return scores, json.loads(scores_csv.with_suffix(".json").read_text())


def evaluate(rows: pd.DataFrame, logit_diff) -> dict:
    p_ai = predict.calibrate(logit_diff.to_numpy(), IDENTITY)
    y = rows["binary_label"].to_numpy()
    y_pred = metrics.predict_labels(p_ai)
    return {
        "n": len(rows),
        **metrics.binary_metrics(y, p_ai),
        "accuracy_by_label": metrics.accuracy_by_group(y, y_pred, rows["label"]),
        "confusion": metrics.confusion_matrix(y, y_pred),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML file in configs/")
    parser.add_argument("--fold", default="screen", help="screen, all, cv0..cv4, or lopo<prompt_id>")
    parser.add_argument("--run-id", help="defaults to <config name>-<fold>-<timestamp>")
    parser.add_argument("--smoke", action="store_true", help="tiny pipeline check: few rows, 1 epoch, nothing logged")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    config_name = Path(args.config).stem
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = args.run_id or f"{'smoke-' if args.smoke else ''}{config_name}-{args.fold}-{stamp}"
    run_dir = CHECKPOINTS_DIR / run_id
    results_dir = run_dir / "results" if args.smoke else config.RESULTS_DIR

    pool = load_trainpool()
    train_rows, val_rows = split_fold(pool, args.fold)
    if args.smoke:
        cfg["epochs"] = 1
        train_rows = sample_by_class(train_rows, SMOKE_ROWS["train"], cfg["seed"], balanced=True)
        val_rows = sample_by_class(val_rows, SMOKE_ROWS["val"], cfg["seed"], balanced=True)
        cfg["train_eval_rows"] = SMOKE_ROWS["train_eval"]
    check_no_test_leak(train_rows, val_rows)
    train_eval_rows = sample_by_class(train_rows, cfg["train_eval_rows"], cfg["seed"])
    fit_rows = oversample_humans(train_rows, cfg["seed"]) if cfg["oversample_humans"] else train_rows
    log(f"run {run_id}: {cfg['base_model']} on fold {args.fold}: {len(train_rows)} train essays "
        f"({len(fit_rows)} after oversampling), {len(val_rows)} validation essays")

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_config.json").write_text(json.dumps({"config": cfg, "fold": args.fold, "run_id": run_id}, indent=2))
    facts = train_adapter(cfg, fit_rows, run_dir)

    eval_rows = pd.concat([val_rows.assign(subset="val"), train_eval_rows.assign(subset="train")], ignore_index=True)
    adapters = [epoch["path"] for epoch in facts["epochs_saved"]]
    scores, scoring = score_epochs(cfg, eval_rows, adapters, run_dir)
    scores = eval_rows[["essay_id", "subset", "binary_label", "label"]].merge(scores, on="essay_id", validate="one_to_one")

    detail = {"run_id": run_id, "config_name": config_name, "fold": args.fold, "config": cfg,
              "git_commit": experiment_log.git_commit(), "n_train": len(train_rows), "n_fit": len(fit_rows),
              "n_val": len(val_rows), **facts, "scoring": scoring, "epochs": []}
    (results_dir / "oof").mkdir(parents=True, exist_ok=True)
    (results_dir / "runs").mkdir(parents=True, exist_ok=True)
    for saved in facts["epochs_saved"]:
        column = Path(saved["path"]).name
        val_scores, train_scores = scores[scores["subset"] == "val"], scores[scores["subset"] == "train"]
        epoch = {**saved, "train_sample": evaluate(train_scores, train_scores[column])}
        if len(val_scores):
            epoch["val"] = evaluate(val_scores, val_scores[column])
            pd.DataFrame({
                "essay_id": val_scores["essay_id"],
                "p_ai": predict.calibrate(val_scores[column].to_numpy(), IDENTITY),
                "logit_diff": val_scores[column],
            }).to_csv(results_dir / "oof" / f"{run_id}-e{saved['epoch']}.csv", index=False)
        detail["epochs"].append(epoch)
        if not args.smoke:
            log_epoch(detail, epoch)
        val = epoch.get("val", {})
        log(f"epoch {saved['epoch']}: val AUC {val.get('auc', float('nan')):.3f} BA {val.get('balanced_accuracy', float('nan')):.3f} "
            f"F1 {val.get('macro_f1', float('nan')):.3f} | train-sample AUC {epoch['train_sample']['auc']:.3f}")

    (results_dir / "runs" / f"{run_id}.json").write_text(json.dumps(detail, indent=2) + "\n")
    log(f"train {facts['train_minutes']:.1f} min, peak {facts['peak_train_mem_gib']:.2f} GiB training / "
        f"{scoring['peak_mem_gib'] or 0:.2f} GiB scoring on {facts['gpu']}; detail in "
        f"{results_dir / 'runs' / f'{run_id}.json'}")


def log_epoch(detail: dict, epoch: dict) -> None:
    val, train = epoch.get("val", {}), epoch["train_sample"]
    experiment_log.append_experiment({
        "run_id": f"{detail['run_id']}-e{epoch['epoch']}",
        "date": datetime.now().isoformat(timespec="seconds"),
        "git_commit": detail["git_commit"],
        "approach": "qlora-finetune",
        "base_model": detail["config"]["base_model"],
        "base_revision": predict.BASE_REVISIONS[detail["config"]["base_model"]],
        "config": json.dumps({**detail["config"], "config_name": detail["config_name"], "epoch": epoch["epoch"]}),
        "seed": detail["config"]["seed"],
        "gpu": detail["gpu"],
        "peak_mem_gib": round(detail["peak_train_mem_gib"], 2),
        "train_minutes": round(epoch["train_minutes"], 2),
        "split_scheme": f"trainpool fold {detail['fold']}: train {detail['n_train']} / val {detail['n_val']}",
        **{m: round(val[m], 4) for m in ("auc", "balanced_accuracy", "macro_f1") if m in val},
        "notes": (
            f"epoch {epoch['epoch']} of {detail['config']['epochs']}; train-sample ({train['n']}) AUC {train['auc']:.3f} "
            f"BA {train['balanced_accuracy']:.3f} F1 {train['macro_f1']:.3f}; "
            + (f"val accuracy by label: " + ", ".join(f"{k} {v:.2f}" for k, v in val["accuracy_by_label"].items()) + "; "
               if val else "no validation rows; ")
            + f"scoring peak {detail['scoring']['peak_mem_gib'] or 0:.2f} GiB; detail in results/runs/{detail['run_id']}.json"
        ),
    })


if __name__ == "__main__":
    main()
