"""scripts/evaluate_test.py on a FAKE test set with a fake predict.py: these tests never touch data/splits/test.csv."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config, experiment_log, metrics

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_test.py"
spec = importlib.util.spec_from_file_location("evaluate_test", SCRIPT)
evaluate_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate_test)

LABELS = ["Human-Written", "AI-Written", "Human-and-AI-Written"]


def fake_test(n=12) -> pd.DataFrame:
    labels = [LABELS[i % 3] for i in range(n)]
    return pd.DataFrame({
        "essay_id": [f"{1000 + i}" for i in range(n)],
        "prompt_id": ["1" if i < n // 2 else str(2 + i % 3) for i in range(n)],
        "prompt": ["Describe a network." if i < n // 2 else "Some seen prompt." for i in range(n)],
        "essay": [("Paragraph one.\n\nParagraph two. " * (1 + i % 4)).strip() for i in range(n)],
        "label": labels,
        "binary_label": [int(label != "Human-Written") for label in labels],
        "test_slice": ["unseen_prompt" if i < n // 2 else "seen_prompt" for i in range(n)],
    })


def fake_predict(input_csv, output_csv, base_only):
    """Stands in for predict.py; checks it is given only the model inputs."""
    df = pd.read_csv(input_csv, dtype=str)
    assert list(df.columns) == evaluate_test.INPUT_COLUMNS  # no labels, no slice
    rng = np.random.default_rng(1 if base_only else 2)
    p_ai = rng.uniform(0, 1, len(df))
    pd.DataFrame({"essay_id": df["essay_id"], "predicted_label": metrics.predict_labels(p_ai),
                  "p_ai": p_ai}).to_csv(output_csv, index=False)
    return "[predict] GPU Tesla T4; peak memory reserved 3.60 GiB\n"


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    test = fake_test()
    monkeypatch.setattr(evaluate_test, "load_test", lambda: test)
    monkeypatch.setattr(evaluate_test, "check_model", lambda: {
        "run_id": "final-all-x", "epoch": 3, "base_model": "Qwen/Qwen3-4B-Instruct-2507", "base_revision": "rev",
        "input_format": {}, "files": {"adapter_model.safetensors": {"sha256": "abc"}}})
    monkeypatch.setattr(evaluate_test, "run_predict", fake_predict)
    monkeypatch.setattr(evaluate_test, "md5", lambda path: "fake")
    for name, file in [("DEV_PREDICTIONS", "dev_predictions.csv"), ("METRICS_OUT", "test_metrics.json"),
                       ("MISCLASSIFIED_OUT", "test_misclassified.csv"), ("ESSAYS_OUT", "test_essays.csv")]:
        monkeypatch.setattr(evaluate_test, name, tmp_path / file)
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(experiment_log, "LOG_PATH", tmp_path / "experiments.csv")
    return test, tmp_path


def test_dev_predictions_and_metrics_agree_exactly(sandbox):
    test, tmp_path = sandbox
    results = evaluate_test.main([])
    dev = pd.read_csv(tmp_path / "dev_predictions.csv", dtype={"essay_id": str})
    assert list(dev.columns) == evaluate_test.DEV_COLUMNS
    assert dev["essay_id"].tolist() == test["essay_id"].tolist()
    assert results == json.loads((tmp_path / "test_metrics.json").read_text())
    # recompute every headline number from the CSV alone
    unseen = (test["test_slice"] == "unseen_prompt").to_numpy()
    for model in ("base", "finetuned"):
        for name, rows in [("overall", dev), ("unseen_prompt", dev[unseen]), ("seen_prompt", dev[~unseen])]:
            m = results["metrics"][model][name]
            assert m["auc"] == metrics.auc(rows["binary_label"], rows[f"p_ai_{model}"])
            assert m["balanced_accuracy"] == metrics.balanced_accuracy(rows["binary_label"],
                                                                       rows[f"predicted_label_{model}"])
            assert m["macro_f1"] == metrics.macro_f1(rows["binary_label"], rows[f"predicted_label_{model}"])
    wrong = pd.read_csv(tmp_path / "test_misclassified.csv", dtype={"essay_id": str})
    assert len(wrong) == int((dev["predicted_label_finetuned"] != dev["binary_label"]).sum())
    assert (tmp_path / "figures" / "test_roc.png").exists()
    log = pd.read_csv(tmp_path / "experiments.csv")
    assert log["approach"].tolist() == ["test-evaluation"] * 3
    assert log["gpu"].tolist() == ["Tesla T4", "Tesla T4", "none (CPU)"]


def test_the_essay_table_matches_dev_predictions_and_adds_the_tfidf_baseline(sandbox):
    test, tmp_path = sandbox
    results = evaluate_test.main([])
    essays = pd.read_csv(tmp_path / "test_essays.csv", dtype={"essay_id": str})
    dev = pd.read_csv(tmp_path / "dev_predictions.csv", dtype={"essay_id": str})
    assert "essay" not in essays.columns  # no essay text leaves the test set
    assert essays["essay_id"].tolist() == dev["essay_id"].tolist()
    for model in evaluate_test.MODELS:
        assert essays[f"p_ai_{model}"].tolist() == dev[f"p_ai_{model}"].tolist()
    assert essays["predicted_label_tfidf"].tolist() == metrics.predict_labels(essays["p_ai_tfidf"]).tolist()
    assert results["metrics"]["tfidf"]["overall"]["auc"] == metrics.auc(essays["binary_label"], essays["p_ai_tfidf"])
    assert results["baseline"]["tfidf"]["features"] == "char25"


def test_the_results_table_prints_full_titles(sandbox, capsys):
    evaluate_test.main([])
    out = capsys.readouterr().out
    assert all(title in out for title in [*evaluate_test.MODELS.values(), *evaluate_test.SLICES.values()])


def test_the_test_set_is_evaluated_only_once(sandbox):
    evaluate_test.main([])
    with pytest.raises(SystemExit, match="already been evaluated"):
        evaluate_test.main([])


@pytest.mark.parametrize("corrupt, message", [
    (lambda p: p.rename(columns={"p_ai": "prob"}), "columns"),
    (lambda p: p.iloc[::-1].reset_index(drop=True), "input order"),
    (lambda p: p.assign(predicted_label=1 - p["predicted_label"]), "exactly when"),
    (lambda p: p.assign(p_ai=np.nan), "finite"),
])
def test_predict_outputs_that_break_the_contract_are_rejected(corrupt, message):
    test = fake_test(6)
    p_ai = np.linspace(0.1, 0.9, 6)
    good = pd.DataFrame({"essay_id": test["essay_id"], "predicted_label": metrics.predict_labels(p_ai), "p_ai": p_ai})
    with pytest.raises(ValueError, match=message):
        evaluate_test.build_dev_predictions(test, good, corrupt(good))
