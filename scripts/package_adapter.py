"""Phase 5 step 2: package the final adapter as submission/model/ and submission/model.zip (docs/PLAN.md Prompt 5).

    python scripts/package_adapter.py                                    # newest checkpoints/final-all-*/epoch_<N>
    python scripts/package_adapter.py --checkpoint checkpoints/<run_id>/epoch_3

Copies ONLY adapter_model.safetensors and adapter_config.json into submission/model/, zips the two at the zip
root (no folders), and verifies the zip by reading it back. Refuses an adapter whose adapter_config.json names a
base other than the one it was trained from, or whose training input format differs from predict.py's
LABEL_MODE / INCLUDE_PROMPT / STRIP_LINEBREAKS. Writes provenance (run, epoch, GPU, peak memory, minutes, file
hashes, calibration) to results/final_model.json, which scripts/evaluate_test.py checks against.
"""
import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict  # noqa: E402
from src import config  # noqa: E402

ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors"]
SUBMISSION_DIR = config.REPO_ROOT / "submission"
CHECKPOINTS_DIR = config.REPO_ROOT / "checkpoints"
FINAL_CONFIG = config.REPO_ROOT / "configs" / "final.yaml"
PROVENANCE = config.RESULTS_DIR / "final_model.json"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def find_checkpoint() -> Path:
    epochs = yaml.safe_load(FINAL_CONFIG.read_text())["epochs"]
    found = sorted(CHECKPOINTS_DIR.glob(f"final-all-*/epoch_{epochs}"))
    if not found:
        sys.exit(f"No {CHECKPOINTS_DIR}/final-all-*/epoch_{epochs}; run "
                 "`python scripts/train.py --config configs/final.yaml --fold all` first.")
    return found[-1]


def check_adapter(checkpoint: Path, detail: dict) -> None:
    missing = [name for name in ADAPTER_FILES if not (checkpoint / name).exists()]
    if missing:
        raise FileNotFoundError(f"{checkpoint} is missing {missing}")
    cfg = detail["config"]
    named = json.loads((checkpoint / "adapter_config.json").read_text())["base_model_name_or_path"]
    if named != cfg["base_model"]:
        raise ValueError(f"adapter_config.json names {named!r}, but the run trained {cfg['base_model']!r}")
    trained = {key: cfg[key] for key in ("label_mode", "include_prompt", "strip_linebreaks")}
    expected = {"label_mode": predict.LABEL_MODE, "include_prompt": predict.INCLUDE_PROMPT,
                "strip_linebreaks": predict.STRIP_LINEBREAKS}
    if trained != expected:
        raise ValueError(f"the adapter was trained with input format {trained}, but predict.py uses {expected}")


def package(checkpoint: Path, detail: dict, out_dir: Path) -> dict:
    """Copy the two adapter files to out_dir/model/, zip them to out_dir/model.zip, verify, return provenance."""
    check_adapter(checkpoint, detail)
    model_dir = out_dir / "model"
    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True)
    files = {}
    for name in ADAPTER_FILES:
        shutil.copy2(checkpoint / name, model_dir / name)
        data = (model_dir / name).read_bytes()
        files[name] = {"bytes": len(data), "sha256": sha256(data)}

    zip_path = out_dir / "model.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ADAPTER_FILES:
            archive.write(model_dir / name, arcname=name)
    with zipfile.ZipFile(zip_path) as archive:
        if sorted(archive.namelist()) != sorted(ADAPTER_FILES):
            raise RuntimeError(f"{zip_path} holds {archive.namelist()}, expected exactly {ADAPTER_FILES} at the root")
        if archive.testzip() is not None:
            raise RuntimeError(f"{zip_path} failed its CRC check")
        for name in ADAPTER_FILES:
            if sha256(archive.read(name)) != files[name]["sha256"]:
                raise RuntimeError(f"{name} in {zip_path} differs from {model_dir / name}")

    epoch = int(checkpoint.name.removeprefix("epoch_"))
    trained = next(e for e in detail["epochs"] if e["epoch"] == epoch)
    base = detail["config"]["base_model"]
    return {
        "packaged": datetime.now().isoformat(timespec="seconds"),
        "run_id": detail["run_id"], "checkpoint": f"checkpoints/{checkpoint.parent.name}/{checkpoint.name}",
        "epoch": epoch, "epochs_configured": detail["config"]["epochs"], "fold": detail["fold"],
        "n_train": detail["n_train"], "training_git_commit": detail["git_commit"],
        "base_model": base, "base_revision": predict.BASE_REVISIONS[base],
        "gpu": detail["gpu"], "compute_dtype": detail["compute_dtype"],
        "peak_train_mem_gib": round(detail["peak_train_mem_gib"], 2),
        "train_minutes": round(trained["train_minutes"], 2),
        "input_format": {"label_mode": predict.LABEL_MODE, "include_prompt": predict.INCLUDE_PROMPT,
                         "strip_linebreaks": predict.STRIP_LINEBREAKS},
        "calibration": predict.CALIBRATION,
        "files": files,
        "model_zip": {"bytes": zip_path.stat().st_size, "sha256": sha256(zip_path.read_bytes()),
                      "contents": sorted(ADAPTER_FILES)},
    }


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, help="an epoch_<n> adapter folder (default: newest final run)")
    args = parser.parse_args(argv)

    checkpoint = args.checkpoint or find_checkpoint()
    detail = json.loads((config.RESULTS_DIR / "runs" / f"{checkpoint.parent.name}.json").read_text())
    provenance = package(checkpoint, detail, SUBMISSION_DIR)
    PROVENANCE.write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Packaged {provenance['checkpoint']} (epoch {provenance['epoch']}, {provenance['n_train']} essays, "
          f"{provenance['train_minutes']:.1f} min, peak {provenance['peak_train_mem_gib']:.2f} GiB on "
          f"{provenance['gpu']}) into {SUBMISSION_DIR / 'model'} and {SUBMISSION_DIR / 'model.zip'} "
          f"({provenance['model_zip']['bytes'] / 2**20:.1f} MiB); zip holds exactly {ADAPTER_FILES}.")
    print(f"Provenance in {PROVENANCE}")
    return provenance


if __name__ == "__main__":
    main()
