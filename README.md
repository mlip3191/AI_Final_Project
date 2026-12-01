# AI Final Project: AI-Detector Fine-Tune

MBAX 6418 final exam. Fine-tune an open-weight LLM with Unsloth (QLoRA) to classify an essay as entirely human-written (0) or AI-involved (1), outputting `predicted_label` and `p_ai`.

- Full plan and design decisions: [docs/PLAN.md](docs/PLAN.md)
- Rules every Claude Code session follows: [CLAUDE.md](CLAUDE.md)

## Layout

| Path | Contents |
|---|---|
| `data/development.csv` | 431 labeled essays |
| `data/splits/` | Train pool, locked test set, fold assignments |
| `src/` | Shared library code |
| `scripts/` | Runnable steps (splits, baselines, training, evaluation) |
| `configs/` | One YAML per training run, named by exploration step; each 4b–4g config changes one setting from `4a-qwen3-4b` |
| `notebooks/` | Colab notebooks, including `submission.ipynb` |
| `results/` | `experiments.csv`, metrics, figures |
| `submission/` | The six deliverable files |

## Workflow

Code is written and committed on a laptop. GPU work runs in Google Colab: the notebook clones this repo, runs on a T4, writes outputs into `results/`, and pushes them back.

### Local setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest tests   # CPU only; a tiny random model stands in for the 4-bit base model
```

### Prediction

```bash
python predict.py --model-dir model/ --input evaluation.csv --output predictions.csv
```

`p_ai` is calibrated with `predict.py`'s `CALIBRATION` (see `results/calibration.md`). Add `--base-only` to score with the base model alone (no adapter, uncalibrated), and `--show-input` to print the first essay's exact model input. Needs a CUDA GPU.

### Zero-shot screen (Colab, T4)

`python scripts/zero_shot_screen.py` scores each candidate base model, with no adapter, on the 68-essay screening validation split. It logs to `results/experiments.csv` and writes `results/zero_shot_screen.md`. Use `--models <id> ...` to re-run a subset.

### Fine-tuning (Colab, needs `pip install unsloth`)

```bash
python scripts/train.py --config configs/4a-qwen3-4b.yaml --fold screen --smoke   # ~5 min pipeline check, logs nothing
python scripts/train.py --config configs/4a-qwen3-4b.yaml --fold screen           # one run
python scripts/run_sweep.py --configs configs/4a-*.yaml --folds screen            # several runs + leaderboard
```

`python scripts/exploration_summary.py` (laptop, CPU) rebuilds `results/exploration_summary.md` from the logged results: every run, what each exploration step showed, the comparison with TF-IDF, and the leakage checks.

`--fold` is `screen`, `cv0`..`cv4`, `lopo<prompt_id>`, or `all`. Each epoch's adapter goes to `checkpoints/<run_id>/epoch_<n>/` (git-ignored, lost when the runtime resets). It is scored in a fresh process with `predict.py`'s code. One row per epoch goes to `results/experiments.csv`, and the detail and loss curve to `results/runs/<run_id>.json`.

### Final model and test evaluation (Phase 5)

```bash
python scripts/calibrate.py                                        # laptop: CALIBRATION from CV out-of-fold predictions
python scripts/train.py --config configs/final.yaml --fold all     # Colab T4: the submitted adapter, all 336 essays
python scripts/package_adapter.py                                  # submission/model/ + model.zip + results/final_model.json
python scripts/evaluate_test.py                                    # Colab: the ONE evaluation on the locked test set
```

`evaluate_test.py` is the only script that reads `data/splits/test.csv`, and it refuses to run twice. It writes `submission/dev_predictions.csv`, `results/test_metrics.json`, `results/figures/test_roc.png` and `results/test_misclassified.csv`. The adapter files are git-ignored, so copy `submission/model.zip` to Google Drive before the runtime resets.

### Submission files (Phase 6, laptop)

```bash
python scripts/make_prompt_examples.py   # submission/prompt_examples.jsonl: one train-pool essay per class, exact model input
python scripts/make_requirements.py      # submission/requirements.txt: pinned from results/final_runtime_freeze.txt
cp predict.py submission/predict.py      # tests/test_submission.py fails if the two ever differ
```

`make_requirements.py` refuses unless the freeze is from the runtime that trained the final adapter (its unsloth, torch, transformers and peft versions must match `results/runs/<final run>.json`). `dev_predictions.csv` comes from Phase 5's `evaluate_test.py`. `model.zip` is git-ignored and kept in Google Drive.

### Colab setup

The repo is public, so cloning needs no token.

1. Set **Runtime → Change runtime type → T4 GPU**.
2. Run this first cell:

```python
import os
if not os.path.exists("/content/AI_Final_Project"):
    !git clone https://github.com/mlip3191/AI_Final_Project.git /content/AI_Final_Project
%cd /content/AI_Final_Project
!git pull
!nvidia-smi
```

Use a T4 for the final training run and the final notebook execution so the reported GPU, peak memory and training time are honest against the ~14 GiB limit. A faster GPU is fine for exploration sweeps; every run logs which GPU it used.

### Saving results from Colab

Outputs land in `results/` inside the Colab clone. Commit and push them before the runtime shuts down. Pushing needs a token:

1. Create a GitHub fine-grained personal access token with **Contents: read and write** on this repo only.
2. In Colab, open **Secrets** (key icon in the left sidebar), add it as `GITHUB_TOKEN`, and enable notebook access.

The token is used only at push time and never stored in the clone or printed. Because the repo is public, never print it in a cell whose output gets committed.

```python
from google.colab import userdata
token = userdata.get("GITHUB_TOKEN")
!git config user.name "<your name>"
!git config user.email "<your GitHub email>"
!git add results/
!git commit -m "Results from Colab run"
!git push https://{token}@github.com/mlip3191/AI_Final_Project.git HEAD:main
```

Then run `git pull` on the laptop. If you'd rather not create a token, download `results/` (or save it to Google Drive) and commit from the laptop instead. Model weights and checkpoints are git-ignored; save any adapter you need to keep to Google Drive.
