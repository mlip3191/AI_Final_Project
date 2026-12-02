# CLAUDE.md

Individual MBA final exam (MBAX 6418): fine-tune an open-weight LLM with Unsloth to classify essays as entirely human-written (0) or AI-involved (1), outputting `predicted_label` and `p_ai`.

**docs/PLAN.md is the source of truth for design decisions.** Follow it; if a task conflicts with it or it doesn't cover something, ask before deciding.

Work one phase of docs/PLAN.md §4 at a time and stop at the end of each phase so the user can run that phase's checks.

## Non-negotiable rules

- **Inputs.** Only the essay text and (optionally) the writing prompt are model inputs. `essay_id` and `prompt_id` are never features.
- **Target and output.** The target is `binary_label`. `predicted_label = 1` if and only if `p_ai >= 0.5`. `p_ai` must be finite and in [0, 1].
- **Locked test set.** `data/splits/test.csv` is LOCKED: no training, tuning, calibration, or model selection may read it. Only `scripts/evaluate_test.py` and the final test-evaluation section of the submission notebook may. There are two exceptions, both after the model is frozen or unable to learn from what they read:
  - The leakage guard in `scripts/train.py` reads only the `essay_id` column, so it can refuse to train on test essays.
  - The Phase 8 fresh-runtime check, `scripts/fresh_runtime_check.py`, reads only the input columns (`essay_id, prompt_id, prompt, essay`). It reruns the submitted model and compares the result with `dev_predictions.csv`.
- **Compute.** Fine-tuning must use Unsloth. Training and inference must each fit in ~14 GiB on one GPU (Colab T4), with no CPU or NVMe offloading.
- **Submission is exactly six files:** `submission.ipynb`, `model.zip` (ONLY `adapter_model.safetensors` + `adapter_config.json`), `predict.py`, `requirements.txt`, `dev_predictions.csv`, `prompt_examples.jsonl`.
- **`predict.py` CLI:** `python predict.py --model-dir model/ --input evaluation.csv --output predictions.csv`. Input columns: `essay_id, prompt_id, prompt, essay`. Output EXACTLY `essay_id, predicted_label, p_ai`, one row per input row, ids preserved unchanged.
- **Experiment log.** Every experiment appends a row to `results/experiments.csv` with: run_id, date, git commit, base model + revision, config, seed, GPU, peak memory GiB, train minutes, split/CV scheme, AUC, balanced accuracy, macro-F1, notes.
- **Training setup.** Load the ORIGINAL base repo at its pinned revision (`use_exact_model_name=True`), with `offload_embedding=False` and `use_gradient_checkpointing=True`. Unsloth's `"unsloth"` checkpointing mode offloads activations to CPU RAM, which breaks the no-offloading rule.
- **One input format.** `predict.py`'s `LABEL_MODE`, `INCLUDE_PROMPT` and `STRIP_LINEBREAKS` must match the config of the submitted adapter. Training builds its text with `predict.fit_input`.
- **Scoring adapters.** Score adapters only with `predict.py` code in a process that never imported Unsloth (`scripts/score_checkpoints.py`). Unsloth patches transformers globally.
- **Integrity.** Seeds fixed everywhere. Never fabricate or hand-edit metrics.
- **Public repo.** The repo is public by the user's choice. Never commit tokens or secrets, and never print them in notebook output.

## Layout

- `data/development.csv`: the 431 labeled essays (`essay_id, prompt_id, prompt, essay, label, binary_label`).
- `data/splits/`: train pool, locked test set, fold assignments.
- `predict.py`: the standalone inference CLI and the single source of the input format (`build_messages`, `render_input`) and scoring method. It must never import `src/`.
- `src/`: shared library code. `scripts/`: runnable steps. `notebooks/`: Colab notebooks.
- `tests/`: pytest, runs on CPU (`.venv/bin/python -m pytest tests`); a tiny random Qwen3 stands in for the 4-bit model.
- `results/`: experiment log, metrics, figures. `submission/`: the six deliverables.
- GPU work runs in Colab (the notebook clones this repo); see README.md.
