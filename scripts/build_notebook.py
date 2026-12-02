"""Phase 7: build notebooks/submission.ipynb from the cells below (docs/PLAN.md Prompt 7), and Phase 8's
notebooks/fresh_check.ipynb (Prompt 8), which runs scripts/fresh_runtime_check.sh in a brand-new Colab runtime.

    python scripts/build_notebook.py

The notebook is generated, so it can be reviewed as code and checked by tests/test_notebook.py: edit the cells here,
not the .ipynb. Run it in Colab on a T4 (Runtime > Run all). The executed copy, with its outputs, is the submitted
submission.ipynb. Tables come from src/report.py, which reads only files the scripts wrote; no metric is typed here.
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

OUTPUT = config.REPO_ROOT / "notebooks" / "submission.ipynb"
FRESH_OUTPUT = config.REPO_ROOT / "notebooks" / "fresh_check.ipynb"  # Phase 8
REPO_URL = "https://github.com/mlip3191/AI_Final_Project.git"


def source(text: str) -> list:
    lines = textwrap.dedent(text).strip("\n").split("\n")
    return [line + "\n" for line in lines[:-1]] + lines[-1:]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source(text)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source(text)}


def todo(text: str) -> dict:
    return md(f"> **TODO (your words):** {textwrap.dedent(text).strip()}")


CELLS = [
    md(f"""
    # Detecting AI involvement in student essays

    **MBAX 6418 final exam.** A QLoRA fine-tune (Unsloth) of Qwen3-4B-Instruct-2507 that reads an essay and its
    writing prompt and outputs `p_ai`, the probability that AI was involved in writing it, with
    `predicted_label = 1` exactly when `p_ai >= 0.5`.

    **To run:** Runtime → Change runtime type → **T4 GPU**, then Runtime → **Run all** (about 30 minutes). The
    notebook clones the project repository ({REPO_URL.removesuffix('.git')}), installs the pinned requirements,
    re-runs the final training and the test evaluation through the project's scripts, and builds every table and
    figure from the files those scripts write. No number in this notebook is typed by hand.
    """),

    md("""
    ## 1. Summary

    - **Model:** Qwen/Qwen3-4B-Instruct-2507 loaded in 4-bit, plus a LoRA adapter trained with Unsloth QLoRA on the
      train pool (§6). The adapter is the submitted `model.zip`; `predict.py` loads the base model at a pinned
      revision and attaches it.
    - **Probability method:** one forward pass over the chat-formatted prompt and essay; the logits of the answer
      letters A (entirely human) and B (AI involved) give a logit difference, which a fixed calibration turns into
      `p_ai` (§4).
    - **Evaluation:** a locked test set, one writing prompt held out entirely, opened only in §8; results for the
      zero-shot base model, the fine-tuned model and a TF-IDF baseline, overall and on seen vs. unseen prompts.
    """),
    todo("""
    one paragraph answering the exam's question: how well does the fine-tuned model detect AI involvement on essays
    it never saw, how does it compare with the base model and the TF-IDF baseline, and should it be used to make
    decisions about individual students (§11)? Cite the headline numbers from the §8 table.
    """),

    md("""
    ## 2. Setup

    Everything runs on one Colab T4. The project code lives in the repository; this notebook clones it and runs its
    scripts. Unsloth is imported only inside the training subprocess (it patches `transformers` globally), and every
    prediction comes from the submitted `predict.py` running in its own process, exactly as a grader runs it.
    """),
    code("""
    import shutil
    import subprocess

    assert shutil.which("nvidia-smi"), "No GPU: Runtime → Change runtime type → T4 GPU, then Run all"
    !nvidia-smi
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    assert gpu == "Tesla T4", f"Run this on a Tesla T4 (the ~14 GiB memory limit); found {gpu!r}"
    """),
    code(f"""
    import os

    REPO_URL = "{REPO_URL}"
    REPO_DIR = "/content/AI_Final_Project"
    if not os.path.exists(REPO_DIR):
        !git clone -q {{REPO_URL}} {{REPO_DIR}}
    %cd {{REPO_DIR}}
    !git log -1 --format="Code: commit %h of %cd, %s" --date=short
    """),
    md("""
    **Install (the exact tested command).** `submission/requirements.txt` pins the versions from the runtime that
    trained the submitted adapter; `scripts/make_requirements.py` generated it from that runtime's `pip freeze`
    (its header names the Python version and GPU). Most of them already match Colab's image and pip leaves those
    alone. If pip changes a package the notebook had already imported, use Runtime → Restart session, then Run all.
    """),
    code("""
    !head -4 submission/requirements.txt
    !pip install -q -r submission/requirements.txt
    !python --version
    """),
    code("""
    import sys

    sys.path.insert(0, REPO_DIR)
    import pandas as pd
    from IPython.display import Image, Markdown, display

    import predict
    from src import config, report

    pd.set_option("display.max_colwidth", 200)
    versions = report.version_table()
    display(versions)
    assert versions["match"].all(), "Installed versions differ from requirements.txt: restart the session, Run all"
    """),
    code("""
    display(report.model_facts())
    """),

    md("""
    ## 3. Data and splits

    The labeled essays are the exam's development file (`data/development.csv`): `essay_id`, `prompt_id`, `prompt`,
    `essay`, the 3-class `label` (Human-Written, AI-Written, Human-and-AI-Written) and the target `binary_label`
    (0 = entirely human-written, 1 = any AI involvement). `scripts/make_splits.py` locked the split once; its seed,
    sizes and MD5 checksums are in `data/splits/split_manifest.json`. One writing prompt is held out entirely, so
    part of the test set measures generalization to an assignment the model never saw.

    **The test set is not read before §8.** Training, exploration, calibration and every choice used only the train
    pool. (`scripts/train.py` reads the test file's `essay_id` column alone, to refuse training on any test essay.)
    """),
    code("""
    display(report.split_table())
    display(report.class_mix())
    display(Image("results/figures/label_by_prompt.png", width=640))
    display(Image("results/figures/line_breaks_by_label.png", width=640))
    """),

    md("""
    ## 4. Input formatting and probability method

    **Input.** `predict.py` builds every model input, for training and inference alike: `scripts/train.py` calls
    `predict.fit_input`, and a test checks that training and inference produce the same token ids. A system
    message, then the writing prompt, the essay between `<essay>` tags and a one-letter question, rendered by the
    base model's own chat template with the generation prompt added and thinking off, so the next token is the
    answer. An essay longer than 2,048 tokens would lose its middle, never the instruction. The exact input for one
    training essay (the first record of the submitted `prompt_examples.jsonl`, whose label is stored beside the
    input, never in it):
    """),
    code("""
    example = report.prompt_examples()[0]
    print(f"essay {example['essay_id']}; reference label, outside the input: {example['label']}\\n")
    print(example["prompt"])
    """),
    md("""
    **Probability.** One forward pass. At the answer position, `logit_diff` = logsumexp of the AI letter logits −
    the logit of A; with the binary target that is logit(B) − logit(A). Then `p_ai = sigmoid(a · logit_diff + b)`,
    clipped to [1e-6, 1 − 1e-6], and `predicted_label = 1` exactly when `p_ai >= 0.5`. The same code scores the base
    model (`--base-only`, a = 1, b = 0) and the fine-tuned adapter, so the before/after comparison differs only in
    the weights.

    **Calibration.** `a` and `b` were fit by `scripts/calibrate.py` on the 5-fold CV out-of-fold predictions of the
    chosen config (never the test set). Two candidates were judged by cross-fitting (fit on four folds, scored on the
    fifth); one was kept only because it beat no calibration:
    """),
    code("""
    print(f"predict.py: CALIBRATION = {predict.CALIBRATION}; --base-only uses {predict.IDENTITY}; "
          f"threshold {predict.THRESHOLD}")
    display(Markdown(report.markdown_section(report.CALIBRATION_NOTE, "Candidates, cross-fitted")))
    """),

    md("""
    ## 5. Exploration log

    Exploration ran before the test set was opened, on the train pool only, changing one thing at a time:

    - **Baselines:** TF-IDF (word 1–2-grams, character 2–5-grams) + logistic regression, 5-fold CV and
      leave-one-prompt-out.
    - **Zero-shot screen:** three candidate base models scored with no fine-tuning (Qwen3-4B-Instruct-2507, Qwen3-8B,
      Phi-4-mini-instruct).
    - **4a:** the three bases fine-tuned with default QLoRA settings on the screening split.
    - **4b–4g:** one-setting ablations of the chosen base: 3-class target, no writing prompt, LoRA rank and
      learning rate, oversampling human essays, line breaks stripped. **4d:** every run scored the checkpoint after
      each epoch.
    - **4h:** the two finalists under 5-fold CV and 7-fold leave-one-prompt-out, for variance estimates.

    Every run appended a row to `results/experiments.csv` (run id, date, git commit, base model and revision, config,
    seed, GPU, peak memory, minutes, split, AUC, balanced accuracy, macro-F1); a reported checkpoint is
    `checkpoints/<run id>/epoch_<n>`. The tables below are those logged results. `RUN_EXPLORATION = True` re-runs
    every step first (appending new runs beside the logged ones):
    """),
    code("""
    print(report.exploration_cost())
    RUN_EXPLORATION = False

    if RUN_EXPLORATION:
        !python scripts/baseline_tfidf.py
        !python scripts/zero_shot_screen.py
        !python scripts/run_sweep.py --configs configs/4a-*.yaml --folds screen
        ablations = "configs/4b-*.yaml configs/4c-*.yaml configs/4e-*.yaml configs/4f-*.yaml configs/4g-*.yaml"
        !python scripts/run_sweep.py --configs {ablations} --folds screen
        !python scripts/run_sweep.py --configs configs/4a-qwen3-4b.yaml configs/4c-no-prompt.yaml --folds cv lopo
        !python scripts/exploration_summary.py
    display(Markdown(report.exploration_tables()))
    """),
    todo("""
    the reasoning, step by step. For each of the zero-shot screen and steps 4a–4h: the question it asked, what the
    table shows (with the noise level in mind: the screening split's validation set is small), and what you
    decided. Then: why the final config is `4a-qwen3-4b` at 3 epochs, what the comparison with TF-IDF means, and
    why the leakage checks matter. (`results/exploration_summary.md` has the per-step numbers.)
    """),
    md("### How I used a coding agent"),
    todo("""
    which coding agent you used and what it did (the code, tests, configs and this generated notebook), versus what
    you did (the GPU runs in Colab, the written sections, the decisions). How you checked its work: the rules you
    set for it in `CLAUDE.md`, the CPU test suite, the fresh-runtime check, reading the logged results. Then one
    important decision you investigated with the agent and how you evaluated its recommendation.
    """),

    md("""
    ## 6. Final training

    The submitted adapter: `configs/final.yaml` (the chosen settings, unchanged from `4a-qwen3-4b`; printed below)
    trained on the whole train pool, on this T4. `scripts/train.py` loads the original base repo at its
    pinned commit (`use_exact_model_name=True`), keeps the embeddings on the GPU (`offload_embedding=False`) and uses
    standard gradient checkpointing (`use_gradient_checkpointing=True`; Unsloth's own mode offloads activations to
    CPU memory). It saves the adapter after every epoch and scores a sample of its training essays with
    `predict.py`'s code in a fresh process. `scripts/package_adapter.py` then copies the last epoch's two adapter
    files into `submission/model/` and `submission/model.zip`.

    GPU training is not bit-for-bit reproducible, so this adapter can differ slightly from earlier runs of the same
    config (§8 compares it with the first one). **This run's adapter is the one evaluated in §8 and submitted,
    whatever its test numbers.**
    """),
    code("""
    !cat configs/final.yaml
    """),
    code("""
    !python scripts/train.py --config configs/final.yaml --fold all
    """),
    code("""
    !python scripts/package_adapter.py
    """),
    code("""
    provenance, run = report.final_run()
    display(report.final_run_table(provenance, run))
    display(Image(str(report.plot_loss(run)), width=640))
    """),

    md("""
    ## 7. Training vs. unseen performance

    The same metrics on essays the model trained on (a sample, scored by the final adapter) and on essays it never
    saw: the chosen config's out-of-fold predictions under 5-fold CV and leave-one-prompt-out, where each essay was
    scored by a fold model trained without it (and, for leave-one-prompt-out, without any essay from its prompt).
    AUC does not depend on the threshold. Balanced accuracy and macro-F1 are shown at the raw threshold
    (`logit_diff >= 0`) and with `predict.py`'s calibration; the calibration was fit on these CV predictions, so the
    calibrated CV figures are in-sample (the cross-fitted ones are in §4). The test rows join this table in §8,
    after the test set is opened.
    """),
    code("""
    display(report.train_vs_unseen(run))
    """),
    todo("""
    how large is the gap between essays the model trained on and essays it never saw, and is it a problem?
    """),

    md("""
    ## 8. Test evaluation

    **This is the first cell that reads `data/splits/test.csv`.** `scripts/evaluate_test.py` checks the file's MD5
    against the split manifest and the packaged adapter's checksums against `results/final_model.json`, then:

    1. runs the submitted `predict.py` twice in fresh processes on the test essays, giving it only `essay_id`,
       `prompt_id`, `prompt` and `essay`: once with `--base-only` (the zero-shot base model) and once with
       `submission/model/` (the fine-tuned adapter, calibrated);
    2. scores the TF-IDF baseline (character 2–5-grams + logistic regression, its fixed Phase 1 settings, fit on
       the whole train pool) for comparison;
    3. writes `submission/dev_predictions.csv` and computes every metric by reading that file back.

    The first final adapter was evaluated once, in Phase 5; `--force` repeats the evaluation for the adapter this
    notebook just trained. Nothing is tuned or selected on these numbers.
    """),
    code("""
    !python scripts/evaluate_test.py --force
    """),
    code("""
    results = report.load_test_metrics()
    display(report.test_table(results))
    display(report.confusion(results))
    display(Image("results/figures/test_roc.png", width=760))
    """),
    md("""
    **Check:** every base and fine-tuned number above, recomputed from `submission/dev_predictions.csv` alone
    (seen/unseen slices from `results/test_essays.csv`). The cell fails if any differs.
    """),
    code("""
    check = report.check_against_dev_predictions(results)
    print(f"All {len(check)} numbers match submission/dev_predictions.csv exactly.")
    display(check)
    """),
    md("""
    **Training vs. unseen, with the test set** (§7's table plus the test rows), and **calibrated vs. raw** on the
    test set (calibration moves only the threshold, so AUC is unchanged):
    """),
    code("""
    display(report.train_vs_unseen(run, include_test=True))
    display(report.calibration_effect())
    """),
    md("""
    **Reproducibility:** this notebook's adapter against the first final adapter (same config, seed and data),
    whose test results were committed in Phase 5 before this notebook ran.
    """),
    code("""
    display(report.compare_with_phase5())
    """),
    todo("""
    explain the differences between the prediction methods: the zero-shot base model vs. the fine-tuned model (what
    the base model's scores do, and why fine-tuning changes them); the fine-tuned model vs. the TF-IDF baseline
    (which ranks better, which makes which mistakes); seen vs. unseen prompts; calibrated vs. raw threshold; and how
    the test results compare with the CV and leave-one-prompt-out estimates, given 95 test essays.
    """),

    md("""
    ## 9. Error analysis

    Which essays the fine-tuned model gets wrong, by 3-class label, formatting and length, next to the TF-IDF
    baseline.
    """),
    code("""
    essays = report.load_test_essays()
    display(report.accuracy_by_label(results))
    display(report.errors_by_feature(essays))
    display(report.misclassified_table())
    """),
    todo("""
    what the errors have in common: which classes are missed, whether formatting (line breaks) or length pushes
    human essays toward "AI", whether the two methods fail on the same essays, and what that says about what the
    model has learned.
    """),

    md("""
    ## 10. One-essay demo

    The exam's command, verbatim, in a clean folder that holds only the submitted `predict.py` and `model/`
    unzipped from the submitted `model.zip`. The essay is a training essay (the first prompt example), so this shows
    the interface, not accuracy.
    """),
    code("""
    import shutil
    import zipfile
    from pathlib import Path

    demo = Path("/content/demo")
    shutil.rmtree(demo, ignore_errors=True)
    (demo / "model").mkdir(parents=True)
    with zipfile.ZipFile("submission/model.zip") as archive:
        assert sorted(archive.namelist()) == report.ADAPTER_FILES, archive.namelist()
        archive.extractall(demo / "model")
    shutil.copy("submission/predict.py", demo / "predict.py")
    one, true_label = report.demo_essay()
    one.to_csv(demo / "one.csv", index=False)
    print(sorted(p.name for p in demo.iterdir()), sorted(p.name for p in (demo / "model").iterdir()))
    display(one)
    """),
    code("""
    !cd /content/demo && python predict.py --model-dir model/ --input one.csv --output one_pred.csv
    """),
    code("""
    prediction = pd.read_csv(demo / "one_pred.csv", dtype={"essay_id": str})
    assert list(prediction.columns) == ["essay_id", "predicted_label", "p_ai"]
    assert prediction["essay_id"].tolist() == one["essay_id"].tolist()
    assert prediction.loc[0, "predicted_label"] == int(prediction.loc[0, "p_ai"] >= 0.5)
    display(prediction)
    print(f"Reference label of this training essay: {true_label}")
    """),

    md("""
    ## 11. Reflection on AI detectors

    The numbers to build on, all computed from the test results above. The base-rate table applies the test set's
    sensitivity and specificity to classes where far fewer essays involve AI than the test set's share.
    """),
    code("""
    rates = report.detector_rates(results)
    print(f"Fine-tuned, all test essays: sensitivity {rates['sensitivity']:.3f}, "
          f"specificity {rates['specificity']:.3f}")
    display(report.base_rate_table(results))
    display(report.reflection_numbers(results, essays))
    """),
    md("### False positives: human essays flagged as AI"),
    todo("""
    cite one or two test essays by id with their `p_ai` (tables above and in §9), explain why the model likely
    flagged them (tone, paragraphing, length), and the consequence: a false academic-integrity accusation, stress,
    grade or disciplinary harm, and the extra risk for writers with formulaic or non-native styles.
    """),
    md("### False negatives: AI-involved essays cleared as human"),
    todo("""
    which essays slip through (by 3-class label), and the consequences: unfairness to honest students and false
    confidence for the instructor.
    """),
    md("### Base rates"),
    todo("""
    use the base-rate table: at realistic shares of AI involvement (5%, 10%, 25%), what share of flagged essays
    would actually be human-written, compared with this test set's share?
    """),
    md("### Verdict"),
    todo("""
    do these results justify using the model alone for decisions about individual students? Say why in numbers:
    the false-positive rate, the seen vs. unseen prompt results, and the formatting reliance (step 4g and §9).
    """),
    md("### Safeguards"),
    todo("""
    the safeguards you would require: a screening signal only, never sole evidence; human review plus process
    evidence (drafts, version history, a conversation with the student); an appeal path; a threshold chosen for
    few false positives; disclosure to students; periodic audits by subgroup and prompt; re-validation whenever the
    writing prompts or the AI tools change.
    """),

    md("""
    ## 12. Submission manifest

    The six deliverables, with sizes and SHA-256 checksums, after checking that `model.zip` holds exactly the two
    adapter files and matches `results/final_model.json`. `submission.ipynb` is this notebook, saved with its
    outputs after the run (File → Download → Download .ipynb). External data: none; every essay comes from the
    exam's development file.

    After this run, the six files passed the exam's "Before Submitting" check in a brand-new Colab T4 runtime
    (`notebooks/fresh_check.ipynb`). Starting from only these files, it unzipped `model.zip`, installed
    `requirements.txt` and ran the exam's `predict.py` command. On all 95 test essays it reproduced
    `dev_predictions.csv` exactly (largest p_ai difference 0). It also handled a one-row CSV, a prompt not seen in
    training, an empty essay and a 6,232-word essay, with peak GPU memory at most 4.26 GiB. The output is
    `results/fresh_runtime_check.txt` in the repo.
    """),
    code("""
    display(report.manifest())
    """),
]


FRESH_CELLS = [
    md("""
    # Fresh-runtime check of the six submission files

    Phase 8: use the six submitted files exactly as a grader would, in a brand-new runtime with nothing from
    `submission.ipynb` in memory, and print PASS or FAIL for each check (`scripts/fresh_runtime_check.sh`).

    **To run:** Runtime → **Disconnect and delete runtime** (so the runtime is brand new) → Runtime → Change runtime
    type → **T4 GPU** → Runtime → **Run all** (about 10 minutes). It takes `model.zip` from Google Drive, where the
    notebook run saved it, and the other five files from GitHub.
    """),

    code("""
    import os
    import shutil

    CHECK_DIR = "/content/fresh_check"
    assert not os.path.exists(CHECK_DIR), "Not a new runtime: Runtime → Disconnect and delete runtime, then Run all"
    assert shutil.which("nvidia-smi"), "No GPU: Runtime → Change runtime type → T4 GPU, then Run all"
    !nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    !python --version
    """),

    md("""
    ## The six files

    Five of them are in the repository's `submission/` folder. `model.zip` is too large for git, so the notebook run
    saved it to Google Drive. The check compares every file with the sha256 that the executed notebook's manifest
    printed, so a wrong or stale `model.zip` fails.
    """),

    code(f"""
    REPO_URL = "{REPO_URL}"
    REPO_DIR = f"{{CHECK_DIR}}/repo"  # the check script, and test.csv for its input columns
    SUBMISSION_DIR = f"{{CHECK_DIR}}/submission"  # exactly the six files
    DRIVE_MODEL_ZIP = "/content/drive/MyDrive/AI_Final_Project/notebook_run/model.zip"

    !git clone -q --depth 1 {{REPO_URL}} {{REPO_DIR}}
    !git -C {{REPO_DIR}} log -1 --format='Repository at commit %h (%cd): %s' --date=short

    from google.colab import drive

    drive.mount("/content/drive")  # if the mount fails: upload model.zip (folder icon) and point DRIVE_MODEL_ZIP at it
    os.makedirs(SUBMISSION_DIR)
    for name in ["submission.ipynb", "predict.py", "requirements.txt", "dev_predictions.csv", "prompt_examples.jsonl"]:
        shutil.copy(f"{{REPO_DIR}}/submission/{{name}}", SUBMISSION_DIR)
    shutil.copy(DRIVE_MODEL_ZIP, SUBMISSION_DIR)
    !ls -l {{SUBMISSION_DIR}}
    """),

    md("""
    ## The check

    In a new work folder that starts with only the six files, the script runs the grader's commands: it unzips
    `model.zip` into `model/`, installs `requirements.txt`, and runs
    `python predict.py --model-dir model/ --input <file>.csv --output <file>_pred.csv` on three inputs:

    - `one.csv`: one essay;
    - `evaluation.csv`: all 95 test essays with the input columns only (`essay_id, prompt_id, prompt, essay`). The
      labels are never read; the result must match `dev_predictions.csv` within 0.001;
    - `edge_cases.csv`: a prompt no essay was written for, an empty essay, and a 6,000+ word essay.

    Between the commands it checks the files, the installed versions, the prompt examples and every output. The last
    line should read `ALL CHECKS PASSED`.
    """),

    code("""
    !bash {REPO_DIR}/scripts/fresh_runtime_check.sh {SUBMISSION_DIR} {REPO_DIR}/data/splits/test.csv {CHECK_DIR}/work
    """),
]


def notebook(cells: list = CELLS) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main(argv=None) -> list:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT.parent)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, cells in {OUTPUT.name: CELLS, FRESH_OUTPUT.name: FRESH_CELLS}.items():
        path = args.output_dir / name
        path.write_text(json.dumps(notebook(cells), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {path} ({len(cells)} cells)")
        written.append(path)
    return written


if __name__ == "__main__":
    main()
