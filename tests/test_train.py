"""The CPU-testable parts of scripts/train.py and scripts/run_sweep.py. Unsloth training itself runs in Colab."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

import predict
from src import config
from src.data import load_trainpool

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train = load_script("train")
run_sweep = load_script("run_sweep")


@pytest.fixture(scope="module")
def pool():
    return load_trainpool()


@pytest.fixture(scope="module")
def qwen_tokenizer():
    pytest.importorskip("jinja2")
    from transformers import AutoTokenizer

    base = predict.DEFAULT_BASE_MODEL
    return AutoTokenizer.from_pretrained(base, revision=predict.BASE_REVISIONS[base])


def test_step_4a_configs_load_with_pinned_base_models():
    paths = sorted(CONFIGS.glob("4a-*.yaml"))
    assert len(paths) == 3
    bases = {train.load_config(path)["base_model"] for path in paths}
    assert bases == {"Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-8B", "microsoft/Phi-4-mini-instruct"}


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("4[b-g]-*.yaml")), ids=lambda p: p.stem)
def test_ladder_configs_change_one_setting_from_the_4a_winner(path):
    baseline = train.load_config(CONFIGS / "4a-qwen3-4b.yaml")
    changed = {key for key, value in train.load_config(path).items() if value != baseline[key]}
    assert changed in [{"label_mode"}, {"include_prompt"}, {"learning_rate"}, {"lora_r", "lora_alpha"},
                       {"oversample_humans"}, {"strip_linebreaks"}]


def test_final_config_is_the_chosen_config_in_predicts_input_format():
    final = train.load_config(CONFIGS / "final.yaml")
    assert final == train.load_config(CONFIGS / "4a-qwen3-4b.yaml")
    assert train.input_format(final) == {"label_mode": predict.LABEL_MODE, "include_prompt": predict.INCLUDE_PROMPT,
                                         "strip_linebreaks": predict.STRIP_LINEBREAKS}
    assert final["base_model"] == predict.DEFAULT_BASE_MODEL


def test_unknown_config_key_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("learning_rat: 1.0e-4\n")
    with pytest.raises(ValueError, match="learning_rat"):
        train.load_config(path)


@pytest.mark.parametrize("fold, n_val", [("screen", 68), ("cv0", 68), ("lopo2", 39), ("all", 0)])
def test_folds_partition_the_train_pool(pool, fold, n_val):
    train_rows, val_rows = train.split_fold(pool, fold)
    assert len(val_rows) == n_val and len(train_rows) + len(val_rows) == len(pool)
    assert not set(train_rows["essay_id"]) & set(val_rows["essay_id"])


@pytest.mark.parametrize("fold", ["cv5", "lopo1", "test", ""])  # prompt 1 is the held-out test prompt
def test_unknown_folds_are_rejected(pool, fold):
    with pytest.raises(ValueError):
        train.split_fold(pool, fold)


def test_leak_guard_refuses_test_essays(pool, monkeypatch, tmp_path):
    train.check_no_test_leak(pool)  # the real train pool is clean
    fake_test = tmp_path / "test.csv"
    pd.DataFrame({"essay_id": [pool["essay_id"].iloc[0]]}).to_csv(fake_test, index=False)
    monkeypatch.setattr(config, "TEST_CSV", fake_test)
    with pytest.raises(RuntimeError, match="refusing to train"):
        train.check_no_test_leak(pool.iloc[:5])


def test_oversampling_balances_the_binary_classes(pool):
    balanced = train.oversample_humans(pool, seed=3407)
    counts = balanced["binary_label"].value_counts()
    assert counts[0] == counts[1] == (pool["binary_label"] == 1).sum()
    assert set(balanced["essay_id"]) == set(pool["essay_id"])  # duplicates only, no new essays


def test_class_samples_keep_both_classes(pool):
    assert set(train.sample_by_class(pool, 8, seed=1, balanced=True)["binary_label"].value_counts()) == {4}
    assert set(train.sample_by_class(pool, 68, seed=1)["binary_label"]) == {0, 1}


@pytest.mark.parametrize("variant", [{}, {"include_prompt": False}, {"strip_linebreaks": True}, {"label_mode": "3class"}])
def test_training_text_is_identical_to_predict_input(pool, qwen_tokenizer, variant):
    """docs/PLAN.md Prompt 4: training and inference must produce identical strings (5 essays, every label)."""
    rows = pd.concat([pool[pool["label"] == label].head(2) for label in config.LABELS]).head(5)
    cfg = {**train.DEFAULTS, **variant}
    fmt = train.input_format(cfg)
    letter_ids = predict.answer_token_ids(qwen_tokenizer, cfg["label_mode"])
    for row, example in zip(rows.itertuples(), train.build_examples(qwen_tokenizer, rows, cfg)):
        text, _, _ = predict.fit_input(qwen_tokenizer, row.prompt, row.essay, 2048, **fmt)
        prefix = example["input_ids"][:-1]
        assert qwen_tokenizer.decode(prefix) == text
        assert prefix == qwen_tokenizer(text, add_special_tokens=False)["input_ids"]
        assert example["labels"][:-1] == [-100] * len(prefix)  # loss only on the answer letter
        assert example["labels"][-1] == example["input_ids"][-1] == letter_ids[train.answer_index(row, cfg["label_mode"])]
    if variant.get("strip_linebreaks"):
        assert "\n" not in text.split("<essay>\n")[1].split("\n</essay>")[0]
    if variant.get("include_prompt") is False:
        assert "Writing prompt:" not in text


def test_collate_pads_right_and_masks_padding():
    batch = train.collate([{"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "labels": [-100, -100, 7]},
                           {"input_ids": [8], "attention_mask": [1], "labels": [8]}], pad_id=0)
    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"].tolist() == [[-100, -100, 7], [8, -100, -100]]


def test_training_refuses_to_start_without_a_gpu(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "unsloth", types.ModuleType("unsloth"))  # Unsloth isn't installed on the laptop
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="No CUDA GPU"):
        train.train_adapter(dict(train.DEFAULTS), pd.DataFrame(), tmp_path)


def test_adapter_config_is_pointed_at_the_original_repo(tmp_path):
    path = tmp_path / "adapter_config.json"
    path.write_text(json.dumps({"base_model_name_or_path": "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit", "r": 16}))
    assert train.fix_adapter_config(tmp_path, "Qwen/Qwen3-4B-Instruct-2507")
    assert json.loads(path.read_text()) == {"base_model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507", "r": 16}
    assert not train.fix_adapter_config(tmp_path, "Qwen/Qwen3-4B-Instruct-2507")


def test_sweep_expands_folds_and_ranks_by_validation_auc():
    assert run_sweep.expand_folds(["cv", "lopo", "screen"], ["3", "2"]) == ["cv0", "cv1", "cv2", "cv3", "cv4",
                                                                            "lopo2", "lopo3", "screen"]

    def detail(name, fold, aucs):
        return {"config_name": name, "fold": fold, "peak_train_mem_gib": 9.5, "epochs": [
            {"epoch": e + 1, "train_minutes": 3.0 * (e + 1), "train_sample": {"auc": 0.99},
             "val": {"auc": auc, "balanced_accuracy": 0.8, "macro_f1": 0.7}} for e, auc in enumerate(aucs)]}

    table = run_sweep.leaderboard([detail("a", "cv0", [0.90, 0.92]), detail("a", "cv1", [0.80, 0.96]),
                                   detail("b", "cv0", [0.93]), detail("a", "lopo2", [0.70, 0.75]),
                                   detail("a", "lopo3", [0.60, 0.65])])
    assert list(zip(table["config"], table["scheme"], table["epoch"])) == [
        ("a", "cv", 2), ("b", "cv", 1), ("a", "cv", 1), ("a", "lopo", 2), ("a", "lopo", 1)]
    assert table.loc[0, "val_auc"] == pytest.approx(0.94) and table.loc[0, "folds"] == 2  # lopo folds kept apart
    assert table.loc[3, "val_auc"] == pytest.approx(0.70) and table.loc[3, "folds"] == 2
    assert "| a | cv | 2 | 2 | 0.940 ± 0.028 |" in run_sweep.format_table(table)
