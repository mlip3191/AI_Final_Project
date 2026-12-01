"""scripts/make_prompt_examples.py: one complete input per class, the label kept outside it, test.csv never read."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import predict
from src import config
from src.data import load_trainpool

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_prompt_examples.py"
spec = importlib.util.spec_from_file_location("make_prompt_examples", SCRIPT)
make_prompt_examples = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_prompt_examples)


@pytest.fixture(scope="module")
def qwen_tokenizer():
    pytest.importorskip("jinja2")
    from transformers import AutoTokenizer

    base = predict.DEFAULT_BASE_MODEL
    return AutoTokenizer.from_pretrained(base, revision=predict.BASE_REVISIONS[base])


def test_one_complete_input_per_class_without_reading_test_csv(tmp_path, monkeypatch, qwen_tokenizer):
    monkeypatch.setattr(config, "TEST_CSV", tmp_path / "locked" / "test.csv")  # any read of it would fail
    out = tmp_path / "prompt_examples.jsonl"
    make_prompt_examples.main(["--output", str(out)])
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    pool = load_trainpool().set_index("essay_id")
    assert [record["label"] for record in records] == config.LABELS
    for record in records:
        assert list(record) == ["essay_id", "label", "messages", "prompt"]
        row = pool.loc[record["essay_id"]]  # the pool's string id, unchanged
        assert record["label"] == row["label"]
        assert record["messages"] == predict.build_messages(row["prompt"], row["essay"])
        assert record["prompt"] == predict.render_input(qwen_tokenizer, record["messages"])
        assert all(label.lower() not in record["prompt"].lower() for label in config.LABELS)


def test_the_pick_does_not_depend_on_file_order():
    pool = load_trainpool()
    picked = make_prompt_examples.pick_essays(pool, 3407)["essay_id"].tolist()
    shuffled = pool.sample(frac=1, random_state=0)
    assert make_prompt_examples.pick_essays(shuffled, 3407)["essay_id"].tolist() == picked


@pytest.mark.parametrize("label", config.LABELS)
def test_an_input_containing_a_label_name_is_refused(qwen_tokenizer, label):
    row = SimpleNamespace(essay_id="1", prompt="Describe a network.", essay=f"This essay is {label.lower()}.",
                          label=label)
    with pytest.raises(ValueError, match="label name"):
        make_prompt_examples.build_record(qwen_tokenizer, row)
