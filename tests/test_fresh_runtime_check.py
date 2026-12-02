"""scripts/fresh_runtime_check.py: each stage's PASS/FAIL checks, on fake submissions and fake predict.py runs (CPU)."""
import hashlib
import importlib.util
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import predict

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "fresh_runtime_check.py"
spec = importlib.util.spec_from_file_location("fresh_runtime_check", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

ESSAYS = ["Networks connect devices.\n\nThey share data.", "An operating system manages memory and files.",
          "Updates patch known vulnerabilities.", "Moore's law describes transistor counts."]
IDS = ["421", "17", "0099", "3"]


def run(stage, *paths, capsys):
    code = check.main([stage, *map(str, paths)])
    return code, capsys.readouterr().out.splitlines()


def lines_with(lines, status):
    return [line for line in lines if line.startswith(status)]


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fake_dev(p_ai) -> pd.DataFrame:
    p_ai = np.asarray(p_ai, dtype=float)
    return pd.DataFrame({"essay_id": IDS, "binary_label": [1, 0, 1, 0], "predicted_label_base": 0, "p_ai_base": 0.1,
                         "predicted_label_finetuned": (p_ai >= 0.5).astype(int), "p_ai_finetuned": p_ai})


def write_model_zip(path, names=check.ADAPTER_FILES, base=predict.DEFAULT_BASE_MODEL):
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            content = json.dumps({"base_model_name_or_path": base}) if name == "adapter_config.json" else "weights"
            archive.writestr(name, content)


def write_notebook(path, manifest: dict, todo=False, ran=True):
    table = "\n".join(f"{name:<24}{digest}" for name, digest in manifest.items())
    cells = [{"cell_type": "markdown", "metadata": {}, "source": ["> **TODO (your words):** x" if todo else "Text"]},
             {"cell_type": "code", "execution_count": 1 if ran else None, "metadata": {}, "source": ["display(m)"],
              "outputs": [{"output_type": "execute_result", "data": {"text/plain": [f"{'file':<24}sha256\n", table]}}]}]
    path.write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 0}))


@pytest.fixture
def submission(tmp_path):
    """A complete fake submission folder whose notebook manifest lists the other five files."""
    folder = tmp_path / "submission"
    folder.mkdir()
    write_model_zip(folder / "model.zip")
    for name in ["predict.py", "requirements.txt", "prompt_examples.jsonl"]:
        shutil.copy(ROOT / "submission" / name, folder / name)
    fake_dev([0.9, 0.2, 0.7, 0.4]).to_csv(folder / "dev_predictions.csv", index=False)
    write_notebook(folder / "submission.ipynb", {name: sha256(folder / name) for name in check.SUBMISSION_FILES[1:]})
    return folder


def test_files_stage_copies_exactly_the_six_files(submission, tmp_path, capsys):
    code, lines = run("files", submission, tmp_path / "work", capsys=capsys)
    assert code == 0 and not lines_with(lines, "FAIL") and len(lines_with(lines, "PASS")) == 8
    assert sorted(path.name for path in (tmp_path / "work").iterdir()) == sorted(check.SUBMISSION_FILES)


@pytest.mark.parametrize("break_it, failing", [
    (lambda folder: (folder / "notes.txt").write_text("x"), "exactly the six submission files"),
    (lambda folder: (folder / "predict.py").write_text("changed"), "predict.py is the file the notebook's manifest"),
    (lambda folder: write_model_zip(folder / "model.zip", names=[*check.ADAPTER_FILES, "README.md"]),
     "model.zip is the file the notebook's manifest"),
    (lambda folder: write_notebook(folder / "submission.ipynb", {}, todo=True), "no TODO placeholder left"),
    (lambda folder: write_notebook(folder / "submission.ipynb", {}, ran=False), "ran top to bottom"),
])
def test_files_stage_fails_on_a_wrong_submission(submission, tmp_path, capsys, break_it, failing):
    break_it(submission)
    code, lines = run("files", submission, tmp_path / "work", capsys=capsys)
    assert code == 1 and any(failing in line for line in lines_with(lines, "FAIL"))


def test_files_stage_refuses_a_used_work_folder(submission, tmp_path):
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "old_pred.csv").write_text("x")
    with pytest.raises(SystemExit, match="not empty"):
        check.main(["files", str(submission), str(tmp_path / "work")])


def test_the_submitted_notebook_manifest_matches_the_committed_files():
    notebook = json.loads((ROOT / "submission" / "submission.ipynb").read_text(encoding="utf-8"))
    manifest = check.notebook_manifest(notebook)
    for name in ["predict.py", "requirements.txt", "dev_predictions.csv", "prompt_examples.jsonl"]:
        assert manifest[name] == sha256(ROOT / "submission" / name), name
    provenance = json.loads((ROOT / "results" / "final_model.json").read_text())
    assert manifest["model.zip"] == provenance["model_zip"]["sha256"]  # the Drive copy must match this


@pytest.fixture
def work(submission, tmp_path):
    folder = tmp_path / "work"
    check.main(["files", str(submission), str(folder)])
    with zipfile.ZipFile(folder / "model.zip") as archive:
        archive.extractall(folder / "model")
    return folder


def test_model_stage(work, capsys):
    code, lines = run("model", work, capsys=capsys)
    assert code == 0 and len(lines_with(lines, "PASS")) == 4


def test_model_stage_rejects_an_unsloth_mirror(work, capsys):
    (work / "model" / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "unsloth/qwen3-4b"}))
    code, lines = run("model", work, capsys=capsys)
    assert code == 1 and any("original base model" in line for line in lines_with(lines, "FAIL"))


def test_versions_stage(work, capsys):
    python = ".".join(map(str, __import__("sys").version_info[:3]))
    (work / "requirements.txt").write_text(f"# They ran under Python {python} on a Tesla T4.\n"
                                           f"pandas=={pd.__version__}\nnumpy=={np.__version__}\n")
    code, lines = run("versions", work, capsys=capsys)
    assert any("every requirements.txt pin" in line for line in lines_with(lines, "PASS"))
    assert any("Python matches" in line for line in lines_with(lines, "PASS"))
    (work / "requirements.txt").write_text("numpy==0.0.1\n")
    code, lines = run("versions", work, capsys=capsys)
    assert code == 1 and any("numpy pinned 0.0.1" in line for line in lines_with(lines, "FAIL"))


def test_examples_stage_renders_the_submitted_examples_identically(work, capsys):
    pytest.importorskip("jinja2")
    code, lines = run("examples", work, capsys=capsys)
    assert code == 0 and len(lines_with(lines, "PASS")) == 7  # 1 + 2 per record


@pytest.fixture
def test_csv(tmp_path):
    test = pd.DataFrame({"essay_id": IDS, "prompt_id": ["1", "1", "4", "6"], "prompt": ["Describe a network."] * 4,
                         "essay": ESSAYS, "label": ["AI-Written", "Human-Written"] * 2, "binary_label": [1, 0, 1, 0],
                         "test_slice": ["unseen_prompt"] * 2 + ["seen_prompt"] * 2})
    path = tmp_path / "splits" / "test.csv"
    path.parent.mkdir()
    test.to_csv(path, index=False)
    (path.parent / "split_manifest.json").write_text(json.dumps({"md5": {"test.csv": hashlib.md5(path.read_bytes())
                                                                         .hexdigest()}}))
    return path


def test_inputs_stage_builds_the_three_inputs_without_labels(work, test_csv, capsys):
    code, lines = run("inputs", work, test_csv, capsys=capsys)
    assert code == 0 and not lines_with(lines, "FAIL")
    read = lambda name: pd.read_csv(work / name, dtype=str, keep_default_na=False)  # noqa: E731
    evaluation, one, edge = read("evaluation.csv"), read("one.csv"), read("edge_cases.csv")
    assert list(evaluation.columns) == list(one.columns) == list(edge.columns) == check.INPUT_COLUMNS
    assert evaluation["essay_id"].tolist() == IDS and one["essay_id"].tolist() == IDS[:1]
    assert edge["essay_id"].tolist() == ["007", "008", "009"]
    assert edge.loc[0, ["prompt_id", "prompt"]].tolist() == list(check.UNSEEN_PROMPT)
    assert edge.loc[1, "essay"] == "" and len(edge.loc[2, "essay"].split()) >= check.LONG_ESSAY_WORDS


def test_inputs_stage_checks_the_locked_split(work, test_csv, capsys):
    test_csv.write_text(test_csv.read_text().replace("Networks", "Network"))
    code, lines = run("inputs", work, test_csv, capsys=capsys)
    assert code == 1 and any("locked split" in line for line in lines_with(lines, "FAIL"))


def fake_runs(work, p_ai, edge_truncated=1, peak="3.48"):
    """What predict.py would write for each input, plus its log."""
    evaluation = pd.read_csv(work / "evaluation.csv", dtype=str, keep_default_na=False)
    p_ai = np.asarray(p_ai, dtype=float)
    pd.DataFrame({"essay_id": evaluation["essay_id"], "predicted_label": (p_ai >= 0.5).astype(int), "p_ai": p_ai}) \
        .to_csv(work / "evaluation_pred.csv", index=False)
    pd.DataFrame({"essay_id": IDS[:1], "predicted_label": [int(p_ai[0] + 0.004 >= 0.5)], "p_ai": [p_ai[0] + 0.004]}) \
        .to_csv(work / "one_pred.csv", index=False)
    pd.DataFrame({"essay_id": ["007", "008", "009"], "predicted_label": [1, 0, 1], "p_ai": [0.8, 0.3, 0.6]}) \
        .to_csv(work / "edge_cases_pred.csv", index=False)
    for name, rows, truncated in [("evaluation", 4, 0), ("one", 1, 0), ("edge_cases", 3, edge_truncated)]:
        (work / f"{name}.log").write_text(f"Loading weights: 100%\n[predict] GPU Tesla T4; peak memory reserved {peak} "
                                          f"GiB\n[predict] {rows} rows ({truncated} truncated) in 9.0 s\n")


@pytest.fixture
def ran(work, test_csv):
    check.main(["inputs", str(work), str(test_csv)])
    return work


def test_outputs_stage_passes_on_correct_predictions(ran, capsys):
    fake_runs(ran, [0.9, 0.2, 0.7, 0.4])
    code, lines = run("outputs", ran, capsys=capsys)
    assert code == 0 and not lines_with(lines, "FAIL") and len(lines_with(lines, "PASS")) == 25


@pytest.mark.parametrize("change, failing", [
    (lambda work: fake_runs(work, [0.9, 0.2, 0.7, 0.402]), "evaluation: p_ai matches dev_predictions.csv"),
    (lambda work: fake_runs(work, [0.9, 0.2, 0.7, 0.4], edge_truncated=0), "shortened to fit"),
    (lambda work: fake_runs(work, [0.9, 0.2, 0.7, 0.4], peak="14.5"), "peak GPU memory"),
    (lambda work: (work / "edge_cases_pred.csv")
     .write_text("essay_id,predicted_label,p_ai\n7,1,0.8\n8,0,0.3\n9,1,0.6\n"), "edge_cases: essay_id unchanged"),
    (lambda work: (work / "one_pred.csv").write_text("essay_id,predicted_label,p_ai\n421,0,0.9\n"),
     "one: predicted_label is 1 exactly when"),
    (lambda work: (work / "one_pred.csv").write_text("essay_id,predicted_label,p_ai,extra\n421,1,0.9,x\n"),
     "one: exactly the 3 output columns"),
    (lambda work: (work / "evaluation_pred.csv").unlink(), "evaluation: predict.py wrote"),
])
def test_outputs_stage_catches_each_broken_rule(ran, capsys, change, failing):
    fake_runs(ran, [0.9, 0.2, 0.7, 0.4])
    change(ran)
    code, lines = run("outputs", ran, capsys=capsys)
    assert code == 1 and any(failing in line for line in lines_with(lines, "FAIL")), lines


def test_shell_script_runs_the_graders_commands_on_every_input():
    script = (ROOT / "scripts" / "fresh_runtime_check.sh").read_text()
    subprocess.run(["bash", "-n", str(ROOT / "scripts" / "fresh_runtime_check.sh")], check=True)
    assert "unzip -q model.zip -d model/" in script and "pip install -q -r requirements.txt" in script
    assert 'python predict.py --model-dir model/ --input "$name.csv" --output "${name}_pred.csv"' in script
    assert f"for name in {' '.join(check.RUNS)}; do" in script
    for stage in ["files", "model", "versions", "examples", "inputs", "outputs"]:
        assert f"$CHECK {stage} " in script
