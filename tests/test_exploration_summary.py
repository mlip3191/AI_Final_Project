"""scripts/exploration_summary.py: its statistics helpers, and a full run on the committed results."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "exploration_summary.py"
spec = importlib.util.spec_from_file_location("exploration_summary", SCRIPT)
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def test_auc_standard_error_matches_hanley_mcneil():
    # AUC 0.5 with 10 + 10 cases: Q1 = Q2 = 1/3, so SE = sqrt((0.25 + 9/12 + 9/12) / 100)
    assert summary.auc_se(0.5, 10, 10) == pytest.approx(np.sqrt(0.0175))


def test_bootstrap_difference_of_identical_scores_is_exactly_zero():
    y = np.array([0, 1] * 20)
    p = np.linspace(0, 1, 40)
    assert summary.bootstrap_auc_diff(y, p, p, reps=50) == (0.0, 0.0, 0.0)
    assert summary.gap_word((0.0, 0.0, 0.0)).startswith("within noise")
    assert summary.gap_word((-0.03, -0.05, -0.01)).startswith("real")


def test_settings_are_described_as_changes_from_the_defaults():
    base = {"base_model": "Qwen/Qwen3-4B-Instruct-2507", "lora_r": 16, "lora_alpha": 32, "learning_rate": 2e-4}
    assert summary.describe(base, base) == "defaults"
    assert summary.describe({**base, "lora_r": 8, "lora_alpha": 16}, base) == "rank 8, alpha 16"
    assert summary.describe({**base, "learning_rate": 5e-5}, base) == "LR 5e-5"
    assert summary.describe({**base, "base_model": "Qwen/Qwen3-8B"}, base) == "Qwen3-8B"


def test_summary_builds_from_the_committed_results(tmp_path, monkeypatch):
    if not any((summary.config.RESULTS_DIR / "runs").glob("4c-no-prompt-lopo*.json")):
        pytest.skip("step 4h results not present")
    monkeypatch.setattr(summary, "BOOTSTRAP_REPS", 50)
    out = tmp_path / "summary.md"
    summary.main(["--output", str(out)])
    text = out.read_text()
    for heading in ["## What each step showed", "## Compared with the TF-IDF baseline", "## Too good to be true?",
                    "## Proposed selection for Phase 5", "## Every run", "## Provenance"]:
        assert heading in text
    assert all(f"**{step}." in text for step in ["4a", "4b", "4c", "4d", "4e", "4f", "4g", "4h"])
