"""The commit tag on each experiment-log row: -dirty only when the code that ran differs from the commit."""
import subprocess

import pytest

from src import config, experiment_log


@pytest.fixture
def repo(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True,
                       capture_output=True)

    for name in ["predict.py", "src/data.py", "results/experiments.csv", "README.md"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    return tmp_path


def test_clean_checkout_and_new_results_are_not_dirty(repo):
    (repo / "results" / "experiments.csv").write_text("x\nrow\n")
    (repo / "results" / "runs").mkdir()
    (repo / "results" / "runs" / "new.json").write_text("{}")
    assert not experiment_log.git_commit().endswith("-dirty")


def test_untracked_cache_outside_code_folders_is_not_dirty(repo):
    (repo / "some_library_cache").mkdir()
    (repo / "some_library_cache" / "compiled.py").write_text("x\n")
    assert not experiment_log.git_commit().endswith("-dirty")


@pytest.mark.parametrize("change", ["modify tracked code", "modify tracked doc", "new script", "new config"])
def test_code_changes_are_dirty(repo, change):
    path = {"modify tracked code": "src/data.py", "modify tracked doc": "README.md",
            "new script": "scripts/new.py", "new config": "configs/new.yaml"}[change]
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text("changed\n")
    assert experiment_log.git_commit().endswith("-dirty")
