"""scripts/package_adapter.py on a random tiny LoRA adapter: exactly two files at the zip root, and its refusals."""
import importlib.util
import zipfile
from pathlib import Path

import pytest

import predict
from conftest import TINY_MODEL
from test_adapters import make_adapter

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "package_adapter.py"
spec = importlib.util.spec_from_file_location("package_adapter", SCRIPT)
package_adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package_adapter)


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.setitem(predict.BASE_REVISIONS, TINY_MODEL, "tiny-revision")
    path = make_adapter(tmp_path / "checkpoints" / "final-all-20261201-000000" / "epoch_3", seed=1)
    (path / "README.md").write_text("model card Unsloth/peft also save; must not be shipped")
    return path


def detail(**config_changes):
    cfg = {"base_model": TINY_MODEL, "label_mode": predict.LABEL_MODE, "include_prompt": predict.INCLUDE_PROMPT,
           "strip_linebreaks": predict.STRIP_LINEBREAKS, "epochs": 3, **config_changes}
    return {"run_id": "final-all-20261201-000000", "config": cfg, "fold": "all", "n_train": 336,
            "git_commit": "abc1234", "gpu": "Tesla T4", "compute_dtype": "fp16", "peak_train_mem_gib": 9.6,
            "epochs": [{"epoch": e, "train_minutes": 3.0 * e} for e in (1, 2, 3)]}


def test_zip_holds_exactly_the_two_adapter_files_at_its_root(checkpoint, tmp_path):
    out = tmp_path / "submission"
    provenance = package_adapter.package(checkpoint, detail(), out)
    with zipfile.ZipFile(out / "model.zip") as archive:
        assert sorted(archive.namelist()) == ["adapter_config.json", "adapter_model.safetensors"]
    assert sorted(p.name for p in (out / "model").iterdir()) == ["adapter_config.json", "adapter_model.safetensors"]
    assert provenance["epoch"] == 3 and provenance["train_minutes"] == 9.0
    assert provenance["calibration"] == predict.CALIBRATION
    # predict.py can load what was packaged
    assert (out / "model" / "adapter_config.json").read_text() == (checkpoint / "adapter_config.json").read_text()


@pytest.mark.parametrize("change, message", [({"include_prompt": not predict.INCLUDE_PROMPT}, "input format"),
                                             ({"base_model": "Qwen/Qwen3-8B"}, "names")])
def test_mismatched_adapters_are_refused(checkpoint, tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        package_adapter.package(checkpoint, detail(**change), tmp_path / "submission")
