"""Scoring with LoRA adapters attached: predict.py's adapter path and scripts/score_checkpoints.py, on CPU.

Random LoRA adapters on the tiny Qwen3 stand in for trained ones; base loading is the only patched step.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import predict
from conftest import TINY_MODEL, TINY_REVISION
from test_predict_io import essays

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_checkpoints.py"


def fresh_tiny():
    """A new tiny base each time, because attaching an adapter modifies the model in place."""
    torch = pytest.importorskip("torch")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TINY_MODEL, revision=TINY_REVISION)
    model = AutoModelForCausalLM.from_pretrained(TINY_MODEL, revision=TINY_REVISION, dtype=torch.float32)
    return model.eval(), tokenizer


def make_adapter(path: Path, seed: int) -> Path:
    import torch
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    model, _ = fresh_tiny()
    lora = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"], init_lora_weights=False)
    get_peft_model(model, lora).save_pretrained(str(path))
    assert json.loads((path / "adapter_config.json").read_text())["base_model_name_or_path"] == TINY_MODEL
    return path


@pytest.fixture
def adapters(tmp_path):
    return [make_adapter(tmp_path / "epoch_1", seed=1), make_adapter(tmp_path / "epoch_2", seed=2)]


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(predict, "load_base", lambda base_model, revision: fresh_tiny())
    monkeypatch.setitem(predict.BASE_REVISIONS, TINY_MODEL, TINY_REVISION)


def test_predict_cli_uses_the_adapter(patched, adapters, tmp_path):
    src = tmp_path / "input.csv"
    essays(3).to_csv(src, index=False)

    def run(*extra):
        out = tmp_path / "out.csv"
        predict.main(["--model-dir", str(adapters[0]), "--input", str(src), "--output", str(out), *extra])
        return pd.read_csv(out, dtype={"essay_id": str})

    with_adapter, base_only = run(), run("--base-only")
    assert list(with_adapter.columns) == ["essay_id", "predicted_label", "p_ai"]
    assert not np.allclose(with_adapter["p_ai"], base_only["p_ai"], atol=1e-4)


def test_calibration_applies_to_the_adapter_only(patched, adapters, tmp_path, monkeypatch):
    fitted = {"a": 1.0, "b": 3.0}
    monkeypatch.setattr(predict, "CALIBRATION", fitted)
    src, out = tmp_path / "input.csv", tmp_path / "out.csv"
    df = essays(3)
    df.to_csv(src, index=False)
    for extra, adapter, calibration in [(["--base-only"], None, predict.IDENTITY), ([], adapters[0], fitted)]:
        predict.main(["--model-dir", str(adapters[0]), "--input", str(src), "--output", str(out), *extra])
        model, tokenizer = predict.load_model(TINY_MODEL, TINY_REVISION, adapter)
        logit_diff, _, _ = predict.score_essays(model, tokenizer, df["prompt"], df["essay"], 2048, 4)
        np.testing.assert_allclose(pd.read_csv(out)["p_ai"], predict.calibrate(logit_diff, calibration), atol=1e-5)


def test_score_checkpoints_scores_each_adapter_like_predict(patched, adapters, tmp_path):
    src, out = tmp_path / "eval.csv", tmp_path / "scores.csv"
    essays(4).to_csv(src, index=False)
    spec = importlib.util.spec_from_file_location("score_checkpoints", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(["--base-model", TINY_MODEL, "--revision", TINY_REVISION, "--input", str(src), "--output", str(out),
                 "--adapters", *map(str, adapters)])

    scores = pd.read_csv(out, dtype={"essay_id": str})
    assert list(scores.columns) == ["essay_id", "epoch_1", "epoch_2"]
    assert not np.allclose(scores["epoch_1"], scores["epoch_2"], atol=1e-4)
    # each column equals what predict.py computes with that adapter alone
    for adapter in adapters:
        model, tokenizer = predict.load_model(TINY_MODEL, TINY_REVISION, adapter)
        df = essays(4)
        expected, _, _ = predict.score_essays(model, tokenizer, df["prompt"], df["essay"], 2048, 4)
        np.testing.assert_allclose(scores[adapter.name], expected, atol=1e-5)
    assert json.loads(out.with_suffix(".json").read_text())["rows"] == 4
