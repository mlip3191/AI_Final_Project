# MBAX 6418 Final — AI-Detector Fine-Tune Gameplan

## 1. How this gets graded, and the winning strategy

Read the assignment as five scored buckets. A "perfect" submission wins every one of them:

| Bucket | What the grader checks | How we win it |
|---|---|---|
| Compliance | Six files, exact column names, `predict.py` CLI works on 1-row and full CSV, model.zip has only 2 files, notebook runs top-to-bottom, scores match `dev_predictions.csv` | Generate every deliverable *from* `predict.py`, then verify in a fresh Colab runtime |
| Methodological rigor | Clean held-out test set, no leakage, seeds, exact revisions, GPU/memory/time, train vs unseen performance | Lock the test split on day 1; model selection only via cross-validation on training data |
| Exploration quality | "Approaches you explored, their performance, and reasoning" | A logged experiment ladder: classical baseline → zero-shot LLMs → fine-tune ×3 bases → ablations → calibration |
| Relative performance | AUC, balanced accuracy, macro-F1 on private essays (familiar + unseen prompts) vs. classmates | Label-token probability method + 3-class training + calibrated 0.5 threshold + unseen-prompt validation |
| Reflection | Specific errors from *your* model, both error types, consequences, individual-decision verdict, safeguards | Quote actual misclassified essays, compute false-accusation rates at realistic prevalence |

**The core technical bet:** fine-tune a ~4B instruct model with QLoRA in Unsloth to answer a single token (A = human, B = AI-involved), and read the probability of AI involvement directly from the logits of those two tokens. This gives a real probability for AUC, makes the "before vs. after fine-tuning" comparison apples-to-apples (same prompt, same method, adapter on/off), and saves as a standard LoRA adapter (exactly `adapter_model.safetensors` + `adapter_config.json`).

**The bar to beat:** a 5-minute TF-IDF + logistic regression already scores AUC ≈ 0.90 on this data (see §2). Your fine-tuned LLM should clear that, and you should show it in the notebook. Realistic target for a strong submission: test AUC ≥ 0.93, balanced accuracy ≥ 0.85, macro-F1 ≥ 0.85.

## 2. What the data already tells us

I profiled `development.csv` (431 essays) before writing this plan. Findings that shape every decision:

- **8 writing prompts**, all intro IT topics (OS vs. apps, network topologies, Moore's Law, etc.), 45–64 essays each. The private set adds unseen prompts, so we must test on a held-out prompt.
- **Labels:** 215 Human-and-AI (mixed), 138 Human, 78 AI-written. Binary: **68% AI-involved / 32% human**. This imbalance matters because the 0.5 threshold is fixed by the rules: balanced accuracy and macro-F1 punish a model that leans toward the majority class.
- **Human essays are very uniform:** mean 322 words, standard deviation only 32. AI essays average 399 words; mixed 357 with long tails (up to 933).
- **Formatting is a strong shortcut:** 69% of human essays have no line breaks; AI essays average ~13 line breaks. Line-break count alone gives AUC 0.74. Keep paragraph breaks in the model input (normalize `\r\n` to `\n`, don't strip them), but run an ablation with breaks removed to show how much the model leans on formatting. That ablation is great reflection material.
- **Mixed essays are the hard class.** In my TF-IDF baseline, AI-written essays were caught 97% of the time but mixed essays only ~78–80%; humans were correctly cleared ~81–86%.

Quick baseline results (logistic regression on TF-IDF, cross-validated over all 431 essays, for reference only; these are *not* test-set numbers):

| Baseline | CV scheme | AUC | Bal. acc | Macro-F1 |
|---|---|---|---|---|
| Word 1–2-grams | Stratified 5-fold | 0.913 | 0.832 | 0.822 |
| Char 2–5-grams | Stratified 5-fold | 0.909 | 0.829 | 0.817 |
| Word 1–2-grams | Leave-one-prompt-out | 0.901 | 0.832 | 0.811 |
| Char 2–5-grams | Leave-one-prompt-out | 0.901 | 0.842 | 0.823 |

Have Claude Code reproduce these in Phase 1 on *your* training split so they appear in the notebook as "Approach 0".

## 3. Locked design decisions (and why)

**Compute.** Claude Code writes the code in a GitHub repo on your machine; you run GPU work in Google Colab (the notebook clones the repo). Use a T4 for the final training run and the final notebook execution so the reported GPU, peak memory, and training time are honest against the ~14 GiB cap. A faster Colab GPU (L4/A100) is fine for the exploration sweeps, but log which GPU each run used, and note that T4 has no bf16, so it trains in fp16.

**Base model candidates (screen 3, submit 1).** Pick ungated, permissively licensed models so the grader's environment can download them without a Hugging Face login:

1. **Qwen3-4B-Instruct-2507**: primary bet. Well-supported in Unsloth, QLoRA-friendly, non-thinking (no `<think>` template surprises), Apache-2.0.
2. **Qwen3-8B (4-bit, thinking disabled)** or another ~7–9B model: tests whether size helps. Fits a T4 in 4-bit with seq length 2048 and batch 1.
3. **One newer family** (e.g., Qwen3.5-4B): check Unsloth's docs first. Unsloth currently advises against 4-bit QLoRA on Qwen3.5 and says it needs transformers v5 and is slow to compile on T4, so it may need 16-bit LoRA. Only keep it if it fits in 14 GiB.

Avoid gated models (Llama, Gemma) unless you confirm the grader can access them; a failed download means a failed evaluation.

**Load from the original repo, not a re-upload.** Load `Qwen/Qwen3-4B-Instruct-2507` with `load_in_4bit=True` and a pinned commit hash. Then open the saved `adapter_config.json` and confirm `base_model_name_or_path` names the original model. Unsloth sometimes maps to its own `unsloth/...-bnb-4bit` mirror; if it does, set the field to the original repo and document the mapping.

**Prediction method (identical before and after fine-tuning).**
- A chat-formatted input with a system message, the writing prompt, the essay inside clear delimiters, and an instruction to answer with one letter.
- The model outputs one token: `A` (entirely human) or `B` (AI-involved).
- `p_ai = softmax([logit_A, logit_B])[B]` at the first assistant position, computed in fp32 and clipped to [1e-6, 1 − 1e-6].
- `predicted_label = int(p_ai >= 0.5)` (rule-mandated).
- Verify `A` and `B` are single tokens and that the training text and inference text use the exact same chat template. For Qwen3 hybrid models, the template injects an empty `<think></think>` block when thinking is disabled, so the two must match.

**Training target variant worth testing: 3-class.** Train on `A` / `B` / `C` (Human / AI-written / Mixed), then `p_ai = 1 − p(A)`. The extra supervision may help the hard mixed class. Ablate it against binary.

**Calibration to the fixed 0.5 threshold.** Fit a one- or two-parameter logistic adjustment (bias, or Platt scaling on the logit difference) on *out-of-fold training predictions*, never on the test set. Store the constants inside `predict.py`. This keeps AUC the same but moves the 0.5 cut to where balanced accuracy and macro-F1 are best. It's fully allowed: the model isn't updated at evaluation, the constants are fixed and documented. An alternative or complement is oversampling human essays to 50/50 in training.

**Split (do once, seed 42, never change).**
- **Test set (~92 essays, ~21%):** one entire writing prompt chosen at random with seed 42 (the "unseen prompt" slice, ~45–64 essays) + a 12% sample of the other seven prompts, stratified by prompt × 3-class label (the "seen prompt" slice).
- **Training pool (~339):** everything else. All model selection happens here via a fixed train/validation split for broad screening, then 5-fold stratified CV plus a leave-one-prompt-out check for the top 2 configs.
- Report test metrics overall *and* split by seen vs. unseen prompt. Few classmates will do this, and it speaks directly to "familiar and unseen writing prompts".

**Default hyperparameters to start from.** LoRA r = 16, alpha = 32, dropout 0, all attention + MLP projections; learning rate 1e-4 to 2e-4, cosine schedule, warmup 5%; 2–3 epochs; batch 1–2 × gradient accumulation 8; max sequence length 2048 (the longest essay is ~1,700 tokens); fp16 on T4; seed 3407; loss on the answer token only (Unsloth `train_on_responses_only`).

## 4. Phase-by-phase execution with Claude Code prompts

Each phase lists what has to happen, a prompt to paste into Claude Code, and what *you* personally check before moving on. The exam says you're responsible for your agent's work, so the checks matter.

### Phase 0: Repo and guardrails (≈1 hour)

**Do:** Create a private GitHub repo (`mbax6418-ai-detector`), put `development.csv` in `data/`, and add a `CLAUDE.md` so Claude Code respects the exam rules in every session. Get a Colab notebook that can clone the repo and see a T4.

**Prompt 0 — scaffold + CLAUDE.md:**
```
I'm doing an individual MBA final exam: fine-tune an open-weight LLM with Unsloth to classify essays as entirely human-written (0) or AI-involved (1), outputting predicted_label and p_ai. Scaffold a Python repo for this:

- folders: data/ (development.csv is here), data/splits/, src/, scripts/, notebooks/, results/, submission/
- a CLAUDE.md that encodes these non-negotiable rules for every future session:
  * Only essay text and (optionally) the writing prompt are model inputs. essay_id/prompt_id are never features.
  * Target is binary_label. predicted_label = 1 iff p_ai >= 0.5. p_ai must be finite and in [0,1].
  * data/splits/test.csv is LOCKED: no training, tuning, calibration, or model selection may read it. Only scripts/evaluate_test.py and the final notebook section may.
  * Fine-tuning must use Unsloth. Training and inference must each fit in ~14 GiB on one GPU (Colab T4), no CPU/NVMe offloading.
  * Submission = six files: submission.ipynb, model.zip (ONLY adapter_model.safetensors + adapter_config.json), predict.py, requirements.txt, dev_predictions.csv, prompt_examples.jsonl.
  * predict.py CLI: python predict.py --model-dir model/ --input evaluation.csv --output predictions.csv ; input columns essay_id, prompt_id, prompt, essay ; output EXACTLY essay_id, predicted_label, p_ai, one row per input, ids preserved.
  * Every experiment appends a row to results/experiments.csv (run_id, date, git commit, base model + revision, config, seed, GPU, peak memory GiB, train minutes, split/CV scheme, AUC, balanced accuracy, macro-F1, notes).
  * Seeds fixed everywhere. Never fabricate or hand-edit metrics.
- requirements-dev.txt for local work (pandas, scikit-learn, matplotlib)
- a .gitignore that excludes model weights, checkpoints, and HF caches
- a README explaining the Colab workflow: the notebook clones this repo, runs on a T4, and writes results back to results/

Don't write any modeling code yet.
```

**You check:** CLAUDE.md says what you'd tell a TA. Colab can `git clone` the private repo (use a GitHub token stored in Colab Secrets) and `nvidia-smi` shows a T4.

### Phase 1: Lock the split, EDA, classical baseline (≈1.5 hours)

**Do:** Create the test split once and commit it. Produce EDA figures and the TF-IDF baseline on the training pool only.

**Prompt 1 — split + EDA + baseline:**
```
Write scripts/make_splits.py (seed 42) that creates:
1) data/splits/test.csv: one entire prompt_id chosen at random with the seed (mark rows test_slice="unseen_prompt") PLUS 12% of the remaining prompts, stratified by prompt_id x label (test_slice="seen_prompt").
2) data/splits/trainpool.csv: everything else.
3) data/splits/folds.csv: for trainpool, a 5-fold StratifiedKFold assignment (stratify on prompt_id x label) and a leave-one-prompt-out group column; plus a fixed 80/20 train/val screening split.
Print class counts per split and assert no essay_id overlap. Save a split_manifest.json with seed, held-out prompt_id, sizes, and an md5 of each file.

Then write scripts/eda.py that works on trainpool only and saves figures to results/figures/: label distribution by prompt, word-count distribution by 3-class label, line-break count by label, and token-length distribution using the Qwen3-4B-Instruct-2507 tokenizer (report max and 99th percentile).

Then write scripts/baseline_tfidf.py: word 1-2gram and char_wb 2-5gram TF-IDF + LogisticRegression(class_weight='balanced'), evaluated with 5-fold CV and leave-one-prompt-out on trainpool. Report AUC (from probabilities), balanced accuracy and macro-F1 (from labels at 0.5), plus per-3-class-label accuracy. Append rows to results/experiments.csv. Don't touch test.csv.
```

**You check:** Which prompt got held out (write it down). Test is ~90 essays with all three classes in both slices. Baseline CV AUC lands around 0.90; if it's wildly different, ask why.

### Phase 2: Shared formatting + `predict.py` first (≈2–3 hours)

**Do:** Build the inference path *before* training. Everything later (validation scores, `dev_predictions.csv`, the notebook demo) calls this one code path, which guarantees your reported numbers match your submitted script.

**Prompt 2 — predict.py and formatting module:**
```
Write a standalone predict.py at the repo root (it must work when copied alone next to an extracted model/ folder, so it can't import from src/). Requirements:

- argparse: --model-dir (required), --input, --output, plus optional --batch-size (default 4), --max-length (default 2048), --base-only (skip the adapter, for the "before fine-tuning" baseline), --base-model (optional override).
- Read the base model name from model-dir/adapter_config.json (base_model_name_or_path). Pin BASE_REVISION as a constant (commit hash). Load the tokenizer from the same base repo + revision.
- Load the base model in 4-bit NF4 (bitsandbytes, fp16 compute for T4) with transformers, then attach the adapter with peft.PeftModel.from_pretrained. model.eval(), torch.no_grad(). No CPU/disk offload (device_map={"":0}).
- One function build_messages(prompt, essay) -> list of chat messages, and render_input(tokenizer, messages) -> the exact string passed to the tokenizer, using apply_chat_template(add_generation_prompt=True). System message: an expert grader of student writing; user message: the writing prompt, then the essay between clear delimiters, then "Was this essay written entirely by a human (answer A), or was AI involved in writing any part of it (answer B)? Answer with a single letter." Normalize \r\n to \n but keep paragraph breaks. Handle missing prompt/essay as empty strings.
- If the input exceeds max-length tokens, truncate the essay from the middle (keep the beginning and end) and never cut the instruction.
- Score: take the logits at the last input position, gather the token ids for "A" and "B" (assert each is a single token, checking the variants with and without a leading space that the chat template actually produces), p_ai = softmax over those two logits in float32, then apply CALIBRATION = {"a": 1.0, "b": 0.0} as sigmoid(a * logit_diff + b) (identity for now). Clip to [1e-6, 1-1e-6]; assert finite.
- Support a 3-class mode via a constant LABEL_MODE ("binary" or "3class"; in 3class, letters A/B/C with p_ai = 1 - p(A)).
- Batched inference with left padding, sorted by length for speed, original row order restored. Read essay_id as a string and write it back unchanged.
- predicted_label = int(p_ai >= 0.5). Write EXACTLY columns essay_id, predicted_label, p_ai.
- Log to stderr: model, revision, adapter path, GPU, peak memory, rows, seconds.

Also write tests/test_predict_io.py that checks the output schema on a 1-row and a 5-row CSV (using a tiny model or mocked scorer so it runs on CPU), and src/metrics.py with auc, balanced_accuracy, macro_f1, confusion_matrix helpers.
```

**You check:** Run `--base-only` on 5 validation essays in Colab. Print the rendered input for one essay and read it yourself: is the prompt there, the essay intact, the template clean, no leaked label?

### Phase 3: Zero-shot screening of base models (≈1.5 hours)

**Do:** Run each candidate base model with `--base-only` on the validation split. These numbers become "before fine-tuning". Expect them to be weak (often near AUC 0.5–0.7, and often biased toward one answer). That's the point of fine-tuning.

**Prompt 3 — zero-shot screening:**
```
Write scripts/zero_shot_screen.py that, for each candidate base model in a list (Qwen/Qwen3-4B-Instruct-2507, Qwen/Qwen3-8B with thinking disabled, and one more I'll name), runs predict.py's scoring in --base-only mode on the screening validation split from folds.csv (NOT test.csv). Record AUC, balanced accuracy, macro-F1, mean p_ai by 3-class label, the fraction predicted AI, peak GPU memory and seconds. Append to results/experiments.csv with approach="zero-shot". Also save a short markdown note explaining that zero-shot uses exactly the same input format and probability method that the fine-tuned model will use.
```

**You check:** Every model loads within ~14 GiB. Note any model that answers "B" for everything (useful "before" commentary).

### Phase 4: Fine-tuning exploration ladder (≈6–10 hours, mostly GPU wall-clock)

**Do:** This is the "quality of exploration" grade. Run a structured sequence, logging every run:

| Step | Experiment | Question it answers |
|---|---|---|
| 4a | Default QLoRA on each of the 3 bases (train/val screen) | Which base learns this task best per GPU-minute? |
| 4b | Best base: binary vs. 3-class target | Does mixed-class supervision help? |
| 4c | With vs. without writing prompt in input | Does prompt context help, especially on unseen prompts? |
| 4d | Epochs 1 / 2 / 3 (save checkpoint each epoch) | Where does it start overfitting? |
| 4e | LoRA rank 8 / 16 / 32 and LR 5e-5 / 1e-4 / 2e-4 | Sensitivity — is the result robust? |
| 4f | Natural class mix vs. oversampled humans to 50/50 | Does balancing fix threshold bias? |
| 4g | Paragraph breaks kept vs. stripped | How much does the model rely on formatting? (reflection material) |
| 4h | Top 2 configs: 5-fold CV + leave-one-prompt-out | Final selection with variance estimates |

Keep it disciplined: change one thing at a time from the current best. If you're short on time, 4a, 4b, 4d, 4h are the must-haves; 4c and 4g are the most interesting to write about.

**Prompt 4 — Unsloth training script:**
```
Write scripts/train.py using Unsloth FastLanguageModel for QLoRA fine-tuning, driven by a YAML config in configs/. It must:

- Load the base model by its ORIGINAL repo id + pinned revision with load_in_4bit=True, max_seq_length from config, dtype=None (fp16 on T4). After saving, assert adapter_config.json base_model_name_or_path is the original repo id; if Unsloth mapped it to an unsloth/* mirror, rewrite it to the original and log that.
- Build training text with the EXACT same build_messages/render_input logic as predict.py (import it by path or copy it, and add a test asserting both produce identical strings for 5 essays), with the assistant answer being "A"/"B" (binary) or "A"/"B"/"C" (3class).
- Use Unsloth's train_on_responses_only so loss is only on the answer token.
- LoRA on q,k,v,o,gate,up,down; configurable r, alpha, dropout, lr, epochs, batch size, grad accumulation, warmup, scheduler, seed, oversample_humans flag, include_prompt flag, strip_linebreaks flag.
- Read only trainpool.csv + folds.csv; a --fold argument selects train/val (screen split, cv fold k, or lopo prompt p). Refuse to start if any essay_id from test.csv is in the training data.
- After each epoch, save the adapter to checkpoints/<run_id>/epoch_<n>/ and score the validation rows with predict.py's scoring function (adapter attached), recording AUC / balanced accuracy / macro-F1 on val AND on a sample of training rows (to show train vs. unseen performance).
- Record GPU name, torch.cuda.max_memory_reserved() in GiB, and training minutes. Append everything to results/experiments.csv and save out-of-fold predictions (essay_id, p_ai, raw logit diff) to results/oof/<run_id>.csv.

Then write scripts/run_sweep.py that runs a list of configs sequentially and prints a leaderboard sorted by validation AUC, with balanced accuracy and macro-F1 alongside.
```

**Prompt 4b — run the ladder (after the script works):**
```
Using scripts/train.py, create configs for exploration steps 4a–4g from my plan [paste the table above], one change at a time from the current best. Run them on the screening split, then run the top 2 configs with 5-fold CV and leave-one-prompt-out. Produce results/exploration_summary.md: a table of every run (approach, key settings, val AUC, BA, macro-F1, peak GiB, minutes), and 3–5 sentences per step on what we learned. Flag any result that looks too good to be true (e.g., AUC = 1.0) and check it for leakage.
```

**You check:** Read `exploration_summary.md` and make sure you could defend each decision out loud. Confirm peak memory < 14 GiB for every run you might submit.

### Phase 5: Calibrate, train the final model, evaluate on test once (≈2 hours)

**Do:**
1. From the CV out-of-fold predictions of the winning config, fit the calibration constants (bias-only or Platt) to maximize balanced accuracy at 0.5. Compare the uncalibrated and calibrated OOF metrics and keep calibration only if it helps.
2. Retrain the winning config on the **entire training pool** with the chosen epoch count, on a **T4**. That's your submitted adapter. Record its checkpoint path, epochs, peak memory, and minutes.
3. **Open the test set for the first time.** Run `predict.py --base-only` and `predict.py` (with adapter) on `test.csv`. Build `dev_predictions.csv` from those two outputs. Compute all metrics from that CSV, overall and by seen/unseen prompt, plus the confusion matrix for the fine-tuned model.

**Prompt 5 — calibrate, final train, test eval:**
```
1) Write scripts/calibrate.py: read the OOF predictions for run <WINNING_RUN> across all 5 CV folds, fit (a) bias-only and (b) Platt scaling on the logit difference, using only those OOF predictions. Report OOF AUC/BA/macro-F1 before and after each. Print the constants to paste into predict.py's CALIBRATION and explain the choice in results/calibration.md.
2) Add configs/final.yaml = winning config, trained on ALL of trainpool for <N> epochs, seed 3407. Save the adapter to submission/model/ with only adapter_model.safetensors and adapter_config.json, then zip as submission/model.zip with those two files at the zip root (no folders). Verify the zip contents programmatically.
3) Write scripts/evaluate_test.py, the ONLY script allowed to read test.csv: run predict.py as a subprocess twice on data/splits/test.csv (once --base-only, once with submission/model/), merge into submission/dev_predictions.csv with EXACTLY essay_id, binary_label, predicted_label_base, p_ai_base, predicted_label_finetuned, p_ai_finetuned. Then compute AUC (from p_ai), balanced accuracy and macro-F1 (from labels) for base and fine-tuned, overall and by test_slice, plus the fine-tuned confusion matrix counts and a ROC plot. Save results/test_metrics.json and results/figures/. Also list every misclassified test essay with essay_id, 3-class label, p_ai, word count, line-break count, and the first 300 characters, for the reflection.
```

**You check:** The metrics computed from `dev_predictions.csv` match `test_metrics.json` exactly. Fine-tuned beats base. Test results are close to the CV estimate. If test is much worse, that's a finding to discuss, not something to "fix" by re-tuning on test. Re-tuning on test would break the rules.

### Phase 6: Remaining deliverables (≈1 hour)

**Prompt 6 — prompt examples + requirements:**
```
1) Write scripts/make_prompt_examples.py: pick three test essays, one per original class (Human-Written, AI-Written, Human-and-AI-Written), and write submission/prompt_examples.jsonl with one JSON object per line: {"essay_id": ..., "label": <original 3-class label>, "messages": <the exact message list predict.py builds>, "prompt": <the exact rendered string fed to the tokenizer>}. The reference label must NOT appear anywhere inside messages or prompt; assert this.
2) Generate submission/requirements.txt pinned to the exact versions installed in the Colab T4 runtime where the final run happened (torch, transformers, peft, bitsandbytes, accelerate, unsloth, unsloth_zoo, trl, datasets, pandas, numpy, scikit-learn, safetensors, matplotlib). Write down the Python version and any extra install steps (e.g., --extra-index-url for torch) for the notebook setup section.
3) Copy predict.py into submission/ with the final CALIBRATION constants, BASE_REVISION and LABEL_MODE, and diff it against the root copy.
```

### Phase 7: Assemble `submission.ipynb` (≈3–4 hours)

**Do:** One notebook, runs top to bottom on a T4, clearly sectioned. It must contain reproducible training and evaluation, not just results. Exploration runs don't all need to re-execute: show them as a logged table with a `RUN_EXPLORATION = False` flag and an explanation, but the **final training run and both test evaluations must execute in the notebook.**

Required section outline:
1. **Title & summary:** the model, headline test metrics, one-paragraph answer.
2. **Setup (clearly labeled):** the exact tested `pip install` commands, the `!python --version` output, a printed package-version table, GPU (`nvidia-smi`), base model + tokenizer repo IDs and commit hashes, seeds.
3. **Data & splits:** sizes, held-out prompt, stratification, a statement that the test set is untouched until §8.
4. **Input formatting & probability method:** the rendered example input, the A/B (or A/B/C) logit method, calibration, threshold rule.
5. **Exploration log:** the classical baseline, zero-shot screen, fine-tune ladder table, CV results with mean ± std, and the reasoning that led to the final config. *This is where the exploration grade lives; write the reasoning yourself.*
6. **Final training:** the config, epochs, checkpoint used, GPU, peak memory, training time, loss curve.
7. **Training vs. unseen performance:** training-set metrics next to CV/test metrics so the overfitting gap is visible.
8. **Test evaluation:** the results table (AUC, BA, macro-F1 for base vs. fine-tuned; overall, seen-prompt, unseen-prompt), the confusion matrix (counts, fine-tuned), the ROC curve, a check that the numbers match `dev_predictions.csv`, and a discussion explaining differences between prediction methods (e.g., zero-shot vs. fine-tuned vs. TF-IDF; calibrated vs. raw).
9. **Error analysis:** misses by 3-class label, length, and formatting.
10. **One-essay demo:** write a 1-row CSV, unzip `model.zip` to `model/`, run `!python predict.py --model-dir model/ --input one.csv --output one_pred.csv` as a fresh process, and display the label and p_ai.
11. **Reflection on AI detectors** (see below).
12. **Submission manifest:** list of six files with checksums.

**Prompt 7 — notebook build:**
```
Build notebooks/submission.ipynb following this section outline: [paste the 12 sections above]. Pull numbers ONLY from results/*.csv/json produced by the scripts. Never type metrics by hand. The final training (configs/final.yaml) and both test evaluations must actually execute in the notebook via the scripts; earlier exploration runs are shown from results/experiments.csv behind RUN_EXPLORATION=False, with a cell that can re-run them. Add an assertion cell that recomputes test metrics from submission/dev_predictions.csv and checks they equal the table shown. Add the one-essay demo that calls predict.py as a subprocess on a 1-row CSV using the extracted model.zip. Leave clearly marked TODO markdown cells for my written explanations and reflection. Don't write my reflection for me; give me a bullet list of the specific numbers and examples I should cite.
```

**Reflection: write this yourself, using your model's actual errors.** Cover:
- **False positives (human flagged as AI):** cite 1–2 actual test essays by ID with their p_ai, and explain why the model likely flagged them (formal tone, multiple paragraphs, length). Consequence: a false academic-integrity accusation, stress, grade or disciplinary harm, and disproportionate risk for writers with formulaic or non-native styles.
- **False negatives (AI-involved cleared as human):** expect these to cluster in the mixed class. Consequences: unfairness to honest students and false confidence for the instructor.
- **Base-rate math:** take your test sensitivity and specificity and compute the share of flagged essays that are actually human at realistic prevalence (5%, 10%, 25% AI-involved), not the 68% in this dataset. That single table makes the "not for individual decisions" argument concrete.
- **Verdict:** your results don't justify using the model alone for decisions about individual students. Say why in numbers (the unseen-prompt drop, the false-positive rate, the formatting reliance from ablation 4g).
- **Safeguards:** use it only as a screening signal and never as sole evidence; require human review plus process evidence (drafts, version history, a conversation with the student); an appeal path; a threshold chosen for low false positives; disclosure to students; periodic audits by subgroup and prompt; re-validation whenever writing prompts or AI tools change.

### Phase 8: Fresh-runtime verification and submit (≈1 hour)

**Do:** Exactly what the exam says, in a brand-new Colab runtime, with nothing from your notebook in memory.

**Prompt 8 — verification script + checklist:**
```
Write scripts/fresh_runtime_check.sh (and an equivalent notebooks/fresh_check.ipynb for Colab) that, starting from only the six files in submission/: unzips model.zip into model/, asserts it contains exactly adapter_model.safetensors and adapter_config.json, pip installs from requirements.txt, runs predict.py on (a) a 1-row CSV and (b) a CSV with all test essays in evaluation format (essay_id, prompt_id, prompt, essay, with no labels), then checks: exact 3 output columns, row count equals input, ids preserved in order, p_ai finite in [0,1], predicted_label == (p_ai >= 0.5), and p_ai matches dev_predictions.csv p_ai_finetuned within 1e-3. Also test an input with a prompt_id/prompt not seen in training, an empty essay, and a very long essay (6,000+ words). Print PASS/FAIL per check.
```

## 5. Final submission checklist

- [ ] `submission.ipynb`: executed top to bottom on T4, with no errors; setup section has tested installs + Python/package versions; base & tokenizer revisions; seeds; splits; epochs; checkpoints for each reported result; input formatting; probability method; GPU, peak memory, training time; train vs. unseen performance; exploration log with reasoning; results table; confusion matrix; reflection; one-essay demo using `predict.py` + extracted `model.zip`.
- [ ] `model.zip`: exactly two files at the root; `adapter_config.json` names the original base model.
- [ ] `predict.py`: standalone; the CLI command from the exam works verbatim; 1-row and full CSV; exactly 3 output columns; no external prediction APIs.
- [ ] `requirements.txt`: pinned to the versions you actually tested.
- [ ] `dev_predictions.csv`: exactly 6 columns, one row per test essay; numbers match the notebook table.
- [ ] `prompt_examples.jsonl`: 3 records, one per original class, complete model input, label kept outside the input.
- [ ] Any external data disclosed with its source and how it was used (or "none used").
- [ ] Fresh-runtime check passed.

## 6. Pitfalls that cost points

| Pitfall | Prevention |
|---|---|
| Test set used for tuning or calibration (leakage) | Locked file + training-script guard + calibration on OOF predictions only |
| Notebook numbers ≠ `dev_predictions.csv` | Build the CSV from `predict.py`; the assertion cell recomputes metrics from it |
| Chat template differs between training and inference | One shared formatting function + a string-equality test |
| `adapter_config.json` points to an Unsloth mirror | Load the original repo; assert/rewrite after saving |
| Gated base model fails to download for grader | Use an ungated Qwen model |
| Model predicts "AI" for almost everything (68% prior) | Oversampling and/or calibration; watch balanced accuracy, not accuracy |
| Out-of-memory on T4 at final run | Measure peak memory on T4 before committing; seq 2048, batch 1, gradient checkpointing |
| `essay_id` reformatted (e.g., `421` → `421.0`) | Read as string, write unchanged; schema test |
| `<think>` tokens or other template quirks shift the answer position | Non-thinking instruct model; print and read a rendered example |
| Reflection is generic | Cite specific essay IDs, p_ai values, and base-rate math from *your* results |
| Synthetic or extra data leaks test essays | If you generate extra mixed essays (optional stretch), build them only from training-pool human essays and disclose the source and method |

## 7. Suggested schedule (~20–25 focused hours)

| Block | Phases | Output |
|---|---|---|
| Day 1 | 0, 1, 2 | Repo, locked split, baselines, working `predict.py --base-only` |
| Day 2 | 3, 4a–4d | Zero-shot table, first fine-tunes, best base chosen |
| Day 3 | 4e–4h | Ablations, CV on top configs, exploration summary |
| Day 4 | 5, 6 | Final adapter, test results, all deliverable files |
| Day 5 | 7, 8 | Notebook with reflection, fresh-runtime pass, submit |

Leave a buffer day before the deadline. Colab GPU availability is the most common thing that goes wrong.
