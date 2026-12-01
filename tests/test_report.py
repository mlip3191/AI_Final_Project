"""src/report.py: the notebook's tables, on the real logged results and on a FAKE test evaluation (never test.csv)."""
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

import predict
from src import config, experiment_log, metrics, report
from test_evaluate_test import evaluate_test, fake_predict, fake_test


@pytest.fixture
def evaluated(tmp_path, monkeypatch):
    """Run evaluate_test.py on a fake test set and point report.py at what it wrote."""
    test = fake_test(24)
    monkeypatch.setattr(evaluate_test, "load_test", lambda: test)
    monkeypatch.setattr(evaluate_test, "check_model", lambda: {
        "run_id": "final-all-x", "epoch": 3, "base_model": "Qwen/Qwen3-4B-Instruct-2507", "base_revision": "rev",
        "input_format": {}, "files": {"adapter_model.safetensors": {"sha256": "abc"}}})
    monkeypatch.setattr(evaluate_test, "run_predict", fake_predict)
    monkeypatch.setattr(evaluate_test, "md5", lambda path: "fake")
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(experiment_log, "LOG_PATH", tmp_path / "experiments.csv")
    paths = {"DEV_PREDICTIONS": "dev_predictions.csv", "METRICS_OUT": "test_metrics.json",
             "MISCLASSIFIED_OUT": "test_misclassified.csv", "ESSAYS_OUT": "test_essays.csv"}
    for name, file in paths.items():
        monkeypatch.setattr(evaluate_test, name, tmp_path / file)
    for name, file in {"DEV_PREDICTIONS": "dev_predictions.csv", "TEST_METRICS": "test_metrics.json",
                       "MISCLASSIFIED": "test_misclassified.csv", "TEST_ESSAYS": "test_essays.csv"}.items():
        monkeypatch.setattr(report, name, tmp_path / file)
    return evaluate_test.main([]), tmp_path


def test_titles_match_the_evaluation_script():
    assert report.TITLES == evaluate_test.TITLES and report.SLICES == evaluate_test.SLICES
    assert report.DEV_COLUMNS == evaluate_test.DEV_COLUMNS


def test_version_table_flags_mismatches(tmp_path):
    path = tmp_path / "requirements.txt"
    path.write_text(f"# header\n--extra-index-url https://x\npandas=={pd.__version__}\nnumpy==0.0.1\n"
                    "not-a-real-package==1.0\n")
    table = report.version_table(path)
    assert table["match"].to_dict() == {"pandas": True, "numpy": False, "not-a-real-package": False}
    assert table.loc["not-a-real-package", "installed"] == "not installed"


def test_split_tables_come_from_the_manifest_and_pool():
    manifest = json.loads(config.SPLIT_MANIFEST.read_text())
    assert report.split_table().loc["Locked test set", "essays"] == str(manifest["sizes"]["test"])
    assert report.class_mix().loc["all", "all"] == manifest["sizes"]["trainpool"]


def test_exploration_tables_show_results_not_the_written_reasoning():
    text = report.exploration_tables()
    assert "#### Step 4h" in text and "| 4a-qwen3-4b |" in text
    assert "What each step showed" not in text and "Proposed selection" not in text
    with pytest.raises(KeyError):
        report.markdown_section(report.EXPLORATION, "No such section")


def test_train_vs_unseen_matches_the_calibration_report():
    _, run = report.final_run()
    table = report.train_vs_unseen(run)
    calibration = json.loads((config.RESULTS_DIR / "calibration.json").read_text())
    cv = table.loc[table.index.str.startswith("5-fold CV")].iloc[0]
    lopo = table.loc[table.index.str.startswith("Leave-one-prompt-out")].iloc[0]
    assert cv["BA raw"] == round(calibration["candidates"]["none"]["cross_fitted"]["balanced_accuracy"], 3)
    assert lopo["BA calibrated"] == round(calibration["lopo_check"]["chosen"]["balanced_accuracy"], 3)
    assert cv["essays"] == lopo["essays"] == 336


def test_final_run_table_and_loss_figure(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path)
    provenance, run = report.final_run()
    table = report.final_run_table(provenance, run)
    assert table.loc["Run", "value"] == provenance["run_id"] == run["run_id"]
    assert report.plot_loss(run).exists()


def test_raw_logit_undoes_the_calibration():
    logit_diff = np.array([-3.0, -0.2, 0.0, 0.17, 2.5])
    assert np.allclose(report.raw_logit(predict.calibrate(logit_diff)), logit_diff)


def test_results_tables_on_a_fake_evaluation(evaluated):
    results, _ = evaluated
    table = report.test_table(results)
    overall = results["metrics"]["finetuned"]["overall"]
    assert table.loc[("Fine-tuned", "All test essays"), "AUC"] == round(overall["auc"], 3)
    assert len(table) == 9  # 3 models x 3 slices
    c = overall["confusion"]
    assert report.confusion(results).to_numpy().tolist() == [[c["tn"], c["fp"]], [c["fn"], c["tp"]]]
    assert len(report.check_against_dev_predictions(results)) == 18  # 2 models x 3 slices x 3 metrics
    assert set(report.calibration_effect().index.get_level_values(0)) == set(report.SLICES.values())
    essays = report.load_test_essays()
    assert report.accuracy_by_label(results)["test essays"].sum() == len(essays)
    assert len(report.errors_by_feature(essays)) == 12  # 2 groups x 2 features x 3 bins
    wrong = int((essays["predicted_label_finetuned"] != essays["binary_label"]).sum())
    assert len(report.misclassified_table()) == wrong
    assert "Sensitivity / specificity (all test essays)" in report.reflection_numbers(results, essays).index


def test_the_dev_predictions_check_catches_a_changed_number(evaluated):
    results, tmp_path = evaluated
    dev = pd.read_csv(tmp_path / "dev_predictions.csv", dtype={"essay_id": str})
    dev.loc[0, "p_ai_finetuned"] = 1 - dev.loc[0, "p_ai_finetuned"]
    dev.loc[0, "predicted_label_finetuned"] = metrics.predict_labels(dev.loc[0, "p_ai_finetuned"])
    dev.to_csv(tmp_path / "dev_predictions.csv", index=False)
    with pytest.raises(AssertionError, match="differ"):
        report.check_against_dev_predictions(results)


def test_base_rate_arithmetic():
    results = {"metrics": {"finetuned": {"overall": {"confusion": {"tn": 90, "fp": 10, "fn": 20, "tp": 80}}}}}
    table = report.base_rate_table(results, prevalences=(0.10,))
    row = table.loc["10%"]  # sensitivity 0.8, specificity 0.9: 80 caught, 90 humans flagged per 1,000
    assert (row["AI-involved per 1,000"], row["of them flagged"], row["humans flagged"]) == (100, 80, 90)
    assert row["flags that are human"] == "53%"
    assert "50% (this test set)" in table.index


def test_phase5_comparison_of_the_phase5_files_shows_no_change(tmp_path, monkeypatch):
    for name, path in {"DEV_PREDICTIONS": "submission/dev_predictions.csv",
                       "FINAL_MODEL": "results/final_model.json"}.items():
        copy = tmp_path / path.split("/")[-1]
        copy.write_text(report.git_show(report.PHASE5_COMMIT, path))
        monkeypatch.setattr(report, name, copy)
    table = report.compare_with_phase5()
    assert table.loc["Largest change in fine-tuned p_ai", "This notebook"] == "0.0000"
    assert table.loc["Essays whose fine-tuned label changed", "This notebook"] == "0"
    dev = pd.read_csv(report.DEV_PREDICTIONS, dtype={"essay_id": str})
    dev.loc[0, "predicted_label_finetuned"] = 1 - dev.loc[0, "predicted_label_finetuned"]
    dev.to_csv(report.DEV_PREDICTIONS, index=False)
    flipped = report.compare_with_phase5().loc["Essays whose fine-tuned label changed", "This notebook"]
    assert flipped == f"1 ['{dev.loc[0, 'essay_id']}']"


def test_demo_essay_is_a_train_pool_essay_in_evaluation_format():
    one, label = report.demo_essay()
    assert list(one.columns) == ["essay_id", "prompt_id", "prompt", "essay"] and len(one) == 1
    assert label == report.prompt_examples()[0]["label"]


def test_manifest_checks_the_zip_and_lists_six_files(tmp_path, monkeypatch):
    model_zip = tmp_path / "model.zip"
    with zipfile.ZipFile(model_zip, "w") as archive:
        for name in report.ADAPTER_FILES:
            archive.writestr(name, "x")
    (tmp_path / "dev_predictions.csv").write_text(",".join(report.DEV_COLUMNS) + "\n")
    provenance = tmp_path / "final_model.json"
    provenance.write_text(json.dumps({"model_zip": {"sha256": hashlib.sha256(model_zip.read_bytes()).hexdigest()}}))
    monkeypatch.setattr(report, "SUBMISSION_DIR", tmp_path)
    monkeypatch.setattr(report, "DEV_PREDICTIONS", tmp_path / "dev_predictions.csv")
    monkeypatch.setattr(report, "FINAL_MODEL", provenance)
    table = report.manifest()
    assert table.index.tolist() == report.SUBMISSION_FILES
    assert table.loc["predict.py", "sha256"] == "MISSING"
    with zipfile.ZipFile(model_zip, "a") as archive:
        archive.writestr("README.md", "x")
    with pytest.raises(AssertionError, match="model.zip holds"):
        report.manifest()
