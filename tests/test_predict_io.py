"""predict.py end to end on CPU. A tiny random Qwen3 stands in for the 4-bit base model; everything else
(tokenizer, chat template, truncation, answer tokens, batching, scoring, CSV output) is the real code path."""
import subprocess
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import predict

TINY_MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"
TINY_REVISION = "92ee0a3c801d3ffbec16626c3b9f5fe60e778253"
OUTPUT_COLUMNS = ["essay_id", "predicted_label", "p_ai"]
# ids that a float or int parse would change
ESSAY_IDS = ["007", "421", "abc-1", "3.0", "1e3"]


def essays(n: int) -> pd.DataFrame:
    return pd.DataFrame({
        "essay_id": ESSAY_IDS[:n],
        "prompt_id": ["9"] * n,
        "prompt": ["Describe the parts of a computer network."] * n,
        "essay": [("Networks connect computers. " * (5 + 7 * i)).strip() + "\r\n\r\nThe end." for i in range(n)],
    })


@pytest.fixture(scope="module")
def tiny():
    torch = pytest.importorskip("torch")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TINY_MODEL, revision=TINY_REVISION)
    model = AutoModelForCausalLM.from_pretrained(TINY_MODEL, revision=TINY_REVISION, dtype=torch.float32)
    model.eval()
    return model, tokenizer


@pytest.fixture
def run_predict(tiny, monkeypatch, tmp_path):
    monkeypatch.setattr(predict, "load_model", lambda base_model, revision, adapter_dir: tiny)

    def run(df: pd.DataFrame, *extra_args) -> pd.DataFrame:
        src, dst = tmp_path / "input.csv", tmp_path / "predictions.csv"
        df.to_csv(src, index=False)
        predict.main(["--model-dir", str(tmp_path / "model"), "--base-only", "--input", str(src), "--output", str(dst),
                      *extra_args])
        return pd.read_csv(dst, dtype={"essay_id": str})

    return run


def check_schema(out: pd.DataFrame, df: pd.DataFrame) -> None:
    assert list(out.columns) == OUTPUT_COLUMNS
    assert list(out["essay_id"]) == list(df["essay_id"])
    assert np.isfinite(out["p_ai"]).all() and out["p_ai"].between(0, 1).all()
    assert (out["predicted_label"] == (out["p_ai"] >= 0.5).astype(int)).all()


def test_one_row(run_predict):
    df = essays(1)
    out = run_predict(df)
    assert len(out) == 1
    check_schema(out, df)


def test_five_rows_keep_ids_and_order(run_predict):
    df = essays(5)
    out = run_predict(df)
    assert len(out) == 5
    check_schema(out, df)


def test_batch_size_does_not_change_scores(run_predict):
    df = essays(5)
    one_at_a_time = run_predict(df, "--batch-size", "1")
    padded_batch = run_predict(df, "--batch-size", "5")
    np.testing.assert_allclose(one_at_a_time["p_ai"], padded_batch["p_ai"], atol=1e-5)


def test_label_columns_are_never_read(run_predict):
    df = essays(3)
    with_labels = df.assign(label=["Human-Written", "AI-Written", "Human-and-AI-Written"], binary_label=[0, 1, 1])
    pd.testing.assert_frame_equal(run_predict(df), run_predict(with_labels))


def test_missing_prompt_column_and_empty_essay(run_predict):
    df = essays(2).drop(columns="prompt")
    df.loc[0, "essay"] = ""
    check_schema(run_predict(df), df)


def test_adapter_required_without_base_only(tmp_path):
    src = tmp_path / "input.csv"
    essays(1).to_csv(src, index=False)
    with pytest.raises(SystemExit):
        predict.main(["--model-dir", str(tmp_path / "missing"), "--input", str(src), "--output", str(tmp_path / "o.csv")])


def test_long_essay_loses_middle_not_instruction(tiny):
    _, tokenizer = tiny
    essay = " ".join(f"word{i}" for i in range(6000))
    text, n_tokens, truncated = predict.fit_input(tokenizer, "The prompt.", essay, max_length=512)
    assert truncated
    assert n_tokens == predict.count_tokens(tokenizer, text) <= 512
    assert "word0 " in text and "word5999" in text and predict.TRUNCATION_MARKER in text
    instruction = predict.render_input(tokenizer, predict.build_messages("p", "e")).split("</essay>")[1]
    assert text.endswith("</essay>" + instruction)


def test_answer_letters_are_distinct_single_tokens(tiny):
    _, tokenizer = tiny
    for mode, letters in predict.LETTERS.items():
        ids = predict.answer_token_ids(tokenizer, mode)
        assert len(set(ids)) == len(letters)


def test_runs_standalone_without_src(tmp_path):
    shutil.copy(Path(predict.__file__), tmp_path / "predict.py")
    result = subprocess.run([sys.executable, "-c", "import predict"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
