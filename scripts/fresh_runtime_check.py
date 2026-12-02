"""Phase 8: check the six submission files the way a grader will use them (docs/PLAN.md Prompt 8).

scripts/fresh_runtime_check.sh runs the grader's own commands (unzip, pip install, python predict.py) in a new work
folder and calls the stages of this file between them; each prints PASS or FAIL per check and exits 1 if any failed:

    files    <submission dir> <work dir>  exactly the six files; the notebook ran and its manifest matches them;
                                          copies them into the new work folder
    model    <work dir>                   model/ holds exactly the two adapter files, for the original base model
    versions <work dir>                   installed packages and Python match requirements.txt; a CUDA GPU
    examples <work dir>                   prompt_examples.jsonl renders identically under the installed versions
    inputs   <work dir> <test.csv>        evaluation.csv (all test essays, no labels), one.csv, edge_cases.csv
    outputs  <work dir>                   each *_pred.csv against its input, and against dev_predictions.csv

It reads only the input columns of data/splits/test.csv (essay_id, prompt_id, prompt, essay), never the labels, to
rerun the frozen model and compare with dev_predictions.csv (CLAUDE.md). It never imports src/: it checks the
submission from the outside, using only the six files.
"""
import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import sys
import zipfile
from importlib import metadata
from pathlib import Path

SUBMISSION_FILES = ["submission.ipynb", "model.zip", "predict.py", "requirements.txt", "dev_predictions.csv",
                    "prompt_examples.jsonl"]
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors"]
INPUT_COLUMNS = ["essay_id", "prompt_id", "prompt", "essay"]
OUTPUT_COLUMNS = ["essay_id", "predicted_label", "p_ai"]
DEV_COLUMNS = ["essay_id", "binary_label", "predicted_label_base", "p_ai_base", "predicted_label_finetuned",
               "p_ai_finetuned"]
LABELS = ["Human-Written", "AI-Written", "Human-and-AI-Written"]
MAX_LENGTH = 2048  # predict.py's --max-length default
DEV_TOLERANCE = 1e-3  # the full test CSV, batched exactly as evaluate_test.py ran it
ONE_ROW_TOLERANCE = 0.01  # a batch of one has no padding, so its fp16 sums differ slightly from a batch of four
MEMORY_LIMIT_GIB = 14.0
LONG_ESSAY_WORDS = 6000
UNSEEN_PROMPT = ("99", "Describe a tradition in your family and what it means to you.")
# predict.py input -> output, and what it is for; the grader's command is run on each by fresh_runtime_check.sh
RUNS = {"one": "one essay (the first test essay)", "evaluation": "all test essays",
        "edge_cases": "unseen prompt, empty essay, 6,000+ word essay"}


class Checks:
    """Prints one PASS/FAIL line per check and remembers whether any failed."""

    def __init__(self):
        self.failed = 0

    def check(self, ok: bool, name: str, detail: str = "") -> bool:
        print(f"{'PASS' if ok else 'FAIL'}  {name}{': ' + detail if detail else ''}", flush=True)
        self.failed += not ok
        return ok

    def note(self, text: str) -> None:
        print(f"NOTE  {text}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_predict(work: Path):
    """The submitted predict.py as a module (it imports only numpy and pandas at the top)."""
    spec = importlib.util.spec_from_file_location("submitted_predict", work / "predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def notebook_manifest(notebook: dict) -> dict:
    """file -> sha256 from the manifest table the executed notebook printed (§12)."""
    text = "".join("".join(output.get("data", {}).get("text/plain", ""))
                   for cell in notebook["cells"] if cell["cell_type"] == "code" for output in cell.get("outputs", []))
    found = {}
    for name in SUBMISSION_FILES:
        match = re.search(rf"^{re.escape(name)}\s+([0-9a-f]{{64}})\s*$", text, flags=re.MULTILINE)
        if match:
            found[name] = match.group(1)
    return found


# Stage: files (standard library only: it runs before pip install)

def stage_files(submission: Path, work: Path, checks: Checks) -> None:
    present = sorted(path.name for path in submission.iterdir())
    checks.check(present == sorted(SUBMISSION_FILES), "exactly the six submission files",
                 ", ".join(present) if present != sorted(SUBMISSION_FILES) else ", ".join(SUBMISSION_FILES))

    notebook = json.loads((submission / "submission.ipynb").read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code" and "".join(cell["source"]).strip()]
    errors = [output for cell in code for output in cell.get("outputs", []) if output["output_type"] == "error"]
    unrun = [cell for cell in code if not cell.get("execution_count")]
    todo = [cell for cell in notebook["cells"] if "TODO (your words)" in "".join(cell["source"])]
    checks.check(not errors and not unrun, "submission.ipynb ran top to bottom",
                 f"{len(code)} code cells executed, {len(errors)} errors" if not unrun else f"{len(unrun)} never ran")
    checks.check(not todo, "submission.ipynb has no TODO placeholder left", f"{len(todo)} left" if todo else "")

    manifest = notebook_manifest(notebook)
    for name in SUBMISSION_FILES[1:]:
        actual = sha256(submission / name) if (submission / name).exists() else "missing"
        expected = manifest.get(name, "not in the notebook's manifest")
        checks.check(actual == expected, f"{name} is the file the notebook's manifest lists", f"sha256 {actual[:16]}")

    if work.exists() and any(work.iterdir()):
        sys.exit(f"{work} is not empty; give a new work folder so the check starts from the six files only.")
    work.mkdir(parents=True, exist_ok=True)
    for name in SUBMISSION_FILES:
        if (submission / name).exists():
            shutil.copy2(submission / name, work / name)


# Stage: model (after unzip model.zip -d model/)

def stage_model(work: Path, checks: Checks) -> None:
    with zipfile.ZipFile(work / "model.zip") as archive:
        names = sorted(archive.namelist())
    checks.check(names == ADAPTER_FILES, "model.zip holds exactly the two adapter files at its root", ", ".join(names))
    extracted = sorted(path.name for path in (work / "model").iterdir())
    checks.check(extracted == ADAPTER_FILES, "model/ holds exactly the two adapter files", ", ".join(extracted))

    predict = load_predict(work)
    base = json.loads((work / "model" / "adapter_config.json").read_text())["base_model_name_or_path"]
    checks.check(base == predict.DEFAULT_BASE_MODEL and base in predict.BASE_REVISIONS,
                 "adapter_config.json names the original base model, pinned in predict.py",
                 f"{base} @ {predict.BASE_REVISIONS.get(base, 'no pinned revision')}")
    checks.check([predict.LABEL_MODE, predict.INCLUDE_PROMPT, predict.STRIP_LINEBREAKS] == ["binary", True, False],
                 "predict.py's input format is the submitted adapter's",
                 f"label mode {predict.LABEL_MODE}, prompt included {predict.INCLUDE_PROMPT}, "
                 f"line breaks stripped {predict.STRIP_LINEBREAKS}, calibration {predict.CALIBRATION}")


# Stage: versions (after pip install -r requirements.txt)

def pinned_versions(path: Path) -> dict:
    lines = [line.strip() for line in path.read_text().splitlines()]
    return dict(line.split("==", 1) for line in lines if "==" in line and not line.startswith("#"))


def installed_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def stage_versions(work: Path, checks: Checks) -> None:
    requirements = work / "requirements.txt"
    pins = pinned_versions(requirements)
    wrong = {name: installed_version(name) for name, version in pins.items() if installed_version(name) != version}
    checks.check(not wrong, "every requirements.txt pin is the installed version",
                 f"{len(pins)} packages" if not wrong else
                 "; ".join(f"{name} pinned {pins[name]}, installed {found}" for name, found in wrong.items()))
    header = re.search(r"Python (\d+\.\d+)\.\d+", requirements.read_text())
    running = ".".join(map(str, sys.version_info[:3]))
    checks.check(header is not None and running.startswith(header.group(1) + "."),
                 "Python matches the version requirements.txt was tested with",
                 f"running {running}, tested {header.group(0) if header else 'not stated'}")

    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    checks.check(gpu is not None, "a CUDA GPU is available (predict.py needs one)", gpu or "none")


# Stage: examples

def stage_examples(work: Path, checks: Checks) -> None:
    from transformers import AutoTokenizer

    predict = load_predict(work)
    base = json.loads((work / "model" / "adapter_config.json").read_text())["base_model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(base, revision=predict.BASE_REVISIONS[base])
    records = [json.loads(line) for line in (work / "prompt_examples.jsonl").read_text(encoding="utf-8").splitlines()]
    checks.check(sorted(record["label"] for record in records) == sorted(LABELS),
                 "prompt_examples.jsonl: one record per original class", ", ".join(r["label"] for r in records))
    for record in records:
        rendered = predict.render_input(tokenizer, record["messages"])
        tokens = predict.count_tokens(tokenizer, record["prompt"])
        inside = (json.dumps(record["messages"]) + record["prompt"]).lower()
        complete = tokens <= MAX_LENGTH and predict.TRUNCATION_MARKER not in rendered
        checks.check(rendered == record["prompt"] and complete,
                     f"essay {record['essay_id']}: stored input is exactly what the installed tokenizer renders",
                     f"{tokens} tokens, complete")
        checks.check(not any(label.lower() in inside for label in LABELS),
                     f"essay {record['essay_id']}: its label ({record['label']}) is outside the model input")
    checks.note(f"rendered with transformers {installed_version('transformers')}")


# Stage: inputs

def stage_inputs(work: Path, test_csv: Path, checks: Checks) -> None:
    import pandas as pd

    manifest = test_csv.with_name("split_manifest.json")
    if manifest.exists():
        expected = json.loads(manifest.read_text())["md5"]["test.csv"]
        actual = hashlib.md5(test_csv.read_bytes()).hexdigest()
        checks.check(actual == expected, "test.csv is the locked split", f"md5 {actual}")
    # Input columns only: the labels are never read.
    evaluation = pd.read_csv(test_csv, dtype=str, keep_default_na=False, usecols=INPUT_COLUMNS)[INPUT_COLUMNS]
    dev = pd.read_csv(work / "dev_predictions.csv", dtype=str, keep_default_na=False)
    checks.check(list(dev.columns) == DEV_COLUMNS, "dev_predictions.csv has exactly its 6 columns",
                 ", ".join(dev.columns))
    checks.check(evaluation["essay_id"].tolist() == dev["essay_id"].tolist(),
                 "dev_predictions.csv has one row per test essay, in the test set's order", f"{len(dev)} rows")
    evaluation.to_csv(work / "evaluation.csv", index=False)
    evaluation.head(1).to_csv(work / "one.csv", index=False)

    first = evaluation.iloc[0]
    long_essay = "\n\n".join([first["essay"]] * (LONG_ESSAY_WORDS // len(first["essay"].split()) + 1))
    edge = pd.DataFrame([
        {"essay_id": "007", "prompt_id": UNSEEN_PROMPT[0], "prompt": UNSEEN_PROMPT[1], "essay": first["essay"]},
        {"essay_id": "008", "prompt_id": first["prompt_id"], "prompt": first["prompt"], "essay": ""},
        {"essay_id": "009", "prompt_id": first["prompt_id"], "prompt": first["prompt"], "essay": long_essay},
    ], columns=INPUT_COLUMNS)
    edge.to_csv(work / "edge_cases.csv", index=False)
    checks.note(f"evaluation.csv: {len(evaluation)} test essays with columns {', '.join(INPUT_COLUMNS)}; "
                f"one.csv: essay {first['essay_id']}")
    checks.note(f"edge_cases.csv: 007 = prompt_id {UNSEEN_PROMPT[0]} with a prompt no essay was written for; "
                f"008 = empty essay; 009 = {len(long_essay.split()):,} words")


# Stage: outputs

def read_log(work: Path, name: str) -> str:
    path = work / f"{name}.log"
    return path.read_text(errors="replace") if path.exists() else ""


def check_output(work: Path, name: str, checks: Checks):
    """The exam's output rules for one predict.py run; returns its predictions, or None if there are none."""
    import numpy as np
    import pandas as pd

    inputs = pd.read_csv(work / f"{name}.csv", dtype=str, keep_default_na=False)
    output_path = work / f"{name}_pred.csv"
    if not checks.check(output_path.exists(), f"{name}: predict.py wrote {output_path.name}", RUNS[name]):
        return None
    out = pd.read_csv(output_path, dtype=str, keep_default_na=False)
    checks.check(list(out.columns) == OUTPUT_COLUMNS, f"{name}: exactly the 3 output columns", ", ".join(out.columns))
    checks.check(len(out) == len(inputs), f"{name}: one row per input row", f"{len(out)} of {len(inputs)}")
    if list(out.columns) != OUTPUT_COLUMNS or len(out) != len(inputs):
        return None
    checks.check(out["essay_id"].tolist() == inputs["essay_id"].tolist(), f"{name}: essay_id unchanged and in order")
    p_ai = pd.to_numeric(out["p_ai"], errors="coerce").to_numpy(dtype=float)
    checks.check(bool(np.all(np.isfinite(p_ai)) and np.all((p_ai >= 0) & (p_ai <= 1))),
                 f"{name}: p_ai finite, in [0, 1]", f"{np.nanmin(p_ai):.4f} to {np.nanmax(p_ai):.4f}")
    labels = out["predicted_label"].tolist()
    expected = ["1" if p >= 0.5 else "0" for p in p_ai]
    checks.check(labels == expected, f"{name}: predicted_label is 1 exactly when p_ai >= 0.5",
                 f"{sum(label == '1' for label in labels)} of {len(labels)} labeled 1")
    peak = re.search(r"peak memory reserved ([\d.]+) GiB", read_log(work, name))
    checks.check(peak is not None and float(peak.group(1)) <= MEMORY_LIMIT_GIB,
                 f"{name}: peak GPU memory within {MEMORY_LIMIT_GIB:g} GiB",
                 f"{peak.group(1)} GiB" if peak else "not in the log")
    return out.assign(p_ai=p_ai)


def stage_outputs(work: Path, checks: Checks) -> None:
    import numpy as np
    import pandas as pd

    dev = pd.read_csv(work / "dev_predictions.csv", dtype={"essay_id": str}).set_index("essay_id")
    full = check_output(work, "evaluation", checks)
    if full is not None:
        gap = np.abs(full["p_ai"].to_numpy() - dev.loc[full["essay_id"], "p_ai_finetuned"].to_numpy())
        checks.check(bool(gap.max() <= DEV_TOLERANCE),
                     f"evaluation: p_ai matches dev_predictions.csv within {DEV_TOLERANCE:g}",
                     f"largest difference {gap.max():.2e}")
        same = (full["predicted_label"].astype(int).to_numpy() == dev.loc[full["essay_id"], "predicted_label_finetuned"]
                .to_numpy())
        checks.check(bool(same.all()), "evaluation: predicted_label matches dev_predictions.csv",
                     f"{int(same.sum())} of {len(same)}")

    one = check_output(work, "one", checks)
    if one is not None:
        essay_id, p_ai = one["essay_id"].iloc[0], one["p_ai"].iloc[0]
        gap = abs(p_ai - dev.loc[essay_id, "p_ai_finetuned"])
        checks.check(gap <= ONE_ROW_TOLERANCE, f"one: p_ai matches dev_predictions.csv within {ONE_ROW_TOLERANCE:g}",
                     f"essay {essay_id}: {p_ai:.4f} vs {dev.loc[essay_id, 'p_ai_finetuned']:.4f} (a batch of one "
                     "has no padding, so its fp16 sums differ slightly)")

    edge = check_output(work, "edge_cases", checks)
    if edge is not None:
        truncated = re.search(r"\((\d+) truncated\)", read_log(work, "edge_cases"))
        checks.check(truncated is not None and truncated.group(1) == "1",
                     "edge_cases: the 6,000+ word essay is shortened to fit, not rejected",
                     f"{truncated.group(1) if truncated else '?'} of 3 inputs truncated to {MAX_LENGTH} tokens")
        checks.note("edge_cases p_ai: " + ", ".join(f"{i} {p:.4f}" for i, p in zip(edge["essay_id"], edge["p_ai"])))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["files", "model", "versions", "examples", "inputs", "outputs"])
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args(argv)
    checks = Checks()
    paths = [path.resolve() for path in args.paths]
    {
        "files": lambda: stage_files(paths[0], paths[1], checks),
        "model": lambda: stage_model(paths[0], checks),
        "versions": lambda: stage_versions(paths[0], checks),
        "examples": lambda: stage_examples(paths[0], checks),
        "inputs": lambda: stage_inputs(paths[0], paths[1], checks),
        "outputs": lambda: stage_outputs(paths[0], checks),
    }[args.stage]()
    return 1 if checks.failed else 0


if __name__ == "__main__":
    sys.exit(main())
