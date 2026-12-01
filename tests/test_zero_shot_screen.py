"""scripts/zero_shot_screen.py end to end on CPU, with the tiny model standing in for each base model."""
import importlib.util
from pathlib import Path

import pandas as pd

import predict
from conftest import TINY_MODEL, TINY_REVISION
from src import config, experiment_log

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "zero_shot_screen.py"


def load_script():
    spec = importlib.util.spec_from_file_location("zero_shot_screen", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_screen_logs_one_row_per_model(tiny, monkeypatch, tmp_path):
    loaded = []

    def fake_load(model_id, revision, adapter_dir):
        loaded.append((model_id, revision, adapter_dir))
        return tiny

    monkeypatch.setattr(predict, "load_model", fake_load)
    monkeypatch.setitem(predict.BASE_REVISIONS, TINY_MODEL, TINY_REVISION)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(experiment_log, "LOG_PATH", tmp_path / "experiments.csv")

    load_script().main(["--models", TINY_MODEL])

    assert loaded == [(TINY_MODEL, TINY_REVISION, None)]  # base model only, pinned revision, no adapter
    log = pd.read_csv(tmp_path / "experiments.csv")
    assert list(log["approach"]) == ["zero-shot"]
    assert log.loc[0, "base_revision"] == TINY_REVISION
    assert 0 <= log.loc[0, "auc"] <= 1 and not log.loc[0, "notes"].startswith("FAILED")

    preds = pd.read_csv(tmp_path / "preds" / f"{log.loc[0, 'run_id']}.csv", dtype={"essay_id": str})
    val_ids = set(pd.read_csv(config.FOLDS_CSV, dtype=str).query("screen_split == 'val'")["essay_id"])
    assert len(preds) == len(val_ids) == 68 and set(preds["essay_id"]) == val_ids
    assert preds["p_ai"].between(0, 1).all()

    note = (tmp_path / "zero_shot_screen.md").read_text()
    assert "exactly the same input format and probability method" in note and TINY_MODEL in note


def test_screen_records_a_failed_model_and_continues(tiny, monkeypatch, tmp_path):
    def flaky_load(model_id, revision, adapter_dir):
        if model_id == "broken/model":
            raise RuntimeError("CUDA out of memory")
        return tiny

    monkeypatch.setattr(predict, "load_model", flaky_load)
    monkeypatch.setitem(predict.BASE_REVISIONS, TINY_MODEL, TINY_REVISION)
    monkeypatch.setitem(predict.BASE_REVISIONS, "broken/model", "0" * 40)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(experiment_log, "LOG_PATH", tmp_path / "experiments.csv")

    load_script().main(["--models", "broken/model", TINY_MODEL])

    log = pd.read_csv(tmp_path / "experiments.csv")
    assert log.loc[0, "notes"].startswith("FAILED: RuntimeError: CUDA out of memory")
    assert not log.loc[1, "notes"].startswith("FAILED")
