#!/usr/bin/env python
"""Score essays as entirely human-written (0) or AI-involved (1).

    python predict.py --model-dir model/ --input evaluation.csv --output predictions.csv

Input columns: essay_id, prompt_id, prompt, essay (other columns are ignored). Output columns, exactly:
essay_id, predicted_label, p_ai, one row per input row in the same order, essay_id unchanged.

Method: the writing prompt and essay go into the model's chat template with an instruction to answer with
one letter (A = entirely human). p_ai is the probability of the AI-involved letter(s) from the logits at the
answer position, so the method is identical before (--base-only) and after fine-tuning.

Standalone: needs only the files in --model-dir and the packages in requirements.txt. Never imports src/.
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
# Pinned commits of base models (and their tokenizers). Any other base model needs --base-revision.
BASE_REVISIONS = {
    "Qwen/Qwen3-4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "microsoft/Phi-4-mini-instruct": "cfbefacb99257ffa30c83adab238a50856ac3083",
}

LABEL_MODE = "binary"  # "binary": A/B; "3class": A/B/C. Letter A always means entirely human-written.
INCLUDE_PROMPT = True  # put the writing prompt in the input
STRIP_LINEBREAKS = False  # collapse paragraph breaks into spaces
# p_ai = sigmoid(a * logit_diff + b) with the adapter, fit by scripts/calibrate.py on the CV out-of-fold predictions
# of 4a-qwen3-4b epoch 3 (results/calibration.md). --base-only always uses IDENTITY: these describe the adapter.
CALIBRATION = {"a": 1.0, "b": -0.1796875}
IDENTITY = {"a": 1.0, "b": 0.0}
P_CLIP = 1e-6
THRESHOLD = 0.5

LETTERS = {"binary": ["A", "B"], "3class": ["A", "B", "C"]}
QUESTIONS = {
    "binary": "Was this essay written entirely by a human (answer A), or was AI involved in writing any part of it "
              "(answer B)? Answer with a single letter.",
    "3class": "Was this essay written entirely by a human (answer A), entirely by AI (answer B), or by a human with "
              "help from AI (answer C)? Answer with a single letter.",
}
SYSTEM_MESSAGE = "You are an expert grader of student writing."
TRUNCATION_MARKER = "\n[...]\n"


def log(message: str) -> None:
    print(f"[predict] {message}", file=sys.stderr, flush=True)


def clean_text(value) -> str:
    """Missing values become ''; \\r\\n and \\r become \\n so paragraph breaks survive in one form."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def prepare_essay(essay, strip_linebreaks: bool = STRIP_LINEBREAKS) -> str:
    text = clean_text(essay)
    return re.sub(r"\s*\n\s*", " ", text) if strip_linebreaks else text


def build_messages(prompt, essay, label_mode: str = LABEL_MODE, include_prompt: bool = INCLUDE_PROMPT,
                   strip_linebreaks: bool = STRIP_LINEBREAKS) -> list:
    prompt_part = f"Writing prompt:\n{clean_text(prompt)}\n\n" if include_prompt else ""
    user = (
        f"{prompt_part}"
        f"Essay:\n<essay>\n{prepare_essay(essay, strip_linebreaks)}\n</essay>\n\n"
        f"{QUESTIONS[label_mode]}"
    )
    return [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": user}]


def render_input(tokenizer, messages: list) -> str:
    """The exact string the model reads; the answer letter is the next token after it."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def fit_input(tokenizer, prompt, essay, max_length: int, label_mode: str = LABEL_MODE,
              include_prompt: bool = INCLUDE_PROMPT, strip_linebreaks: bool = STRIP_LINEBREAKS):
    """Rendered input of at most max_length tokens. A long essay loses its middle; the instruction is never cut.

    Returns (text, n_tokens, truncated).
    """
    def render(essay_text):
        return render_input(tokenizer, build_messages(prompt, essay_text, label_mode, include_prompt, strip_linebreaks))

    essay = prepare_essay(essay, strip_linebreaks)
    text = render(essay)
    n_tokens = count_tokens(tokenizer, text)
    if n_tokens <= max_length:
        return text, n_tokens, False

    essay_ids = tokenizer(essay, add_special_tokens=False)["input_ids"]
    keep = len(essay_ids) - (n_tokens - max_length) - count_tokens(tokenizer, TRUNCATION_MARKER)
    while keep > 0:
        tail = keep // 2
        short = (tokenizer.decode(essay_ids[: keep - tail]) + TRUNCATION_MARKER
                 + tokenizer.decode(essay_ids[len(essay_ids) - tail:]))
        text = render(short)
        n_tokens = count_tokens(tokenizer, text)
        if n_tokens <= max_length:
            return text, n_tokens, True
        keep -= n_tokens - max_length
    raise ValueError(f"--max-length {max_length} leaves no room for the essay after the prompt and instruction")


def answer_token_ids(tokenizer, label_mode: str = LABEL_MODE) -> list:
    """Token id of each answer letter, as the chat template itself places it after the generation prompt.

    Checks whether the template puts the letter with or without a leading space, and that it is one token.
    """
    messages = build_messages("prompt", "essay", label_mode)
    prefix = render_input(tokenizer, messages)
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    ids = []
    for letter in LETTERS[label_mode]:
        full = tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": letter}], tokenize=False, enable_thinking=False
        )
        if not full.startswith(prefix):
            raise ValueError("chat template renders an answered conversation that does not extend the input prompt")
        answer = full[len(prefix):]
        variant = next((v for v in (letter, " " + letter) if answer.startswith(v)), None)
        if variant is None:
            raise ValueError(f"chat template renders the answer as {answer[:20]!r}, not {letter!r} or {' ' + letter!r}")
        full_ids = tokenizer(prefix + variant, add_special_tokens=False)["input_ids"]
        if full_ids[: len(prefix_ids)] != prefix_ids or len(full_ids) != len(prefix_ids) + 1:
            raise ValueError(f"answer {variant!r} is not a single token after the input prompt")
        ids.append(full_ids[-1])
    return ids


def calibrate(logit_diff: np.ndarray, calibration: dict = CALIBRATION) -> np.ndarray:
    p_ai = 1.0 / (1.0 + np.exp(-(calibration["a"] * logit_diff + calibration["b"])))
    return np.clip(p_ai, P_CLIP, 1 - P_CLIP)


def score_texts(model, tokenizer, texts: list, lengths: list, letter_ids: list, batch_size: int) -> np.ndarray:
    """Raw logit difference log P(AI letters) - log P(A) at the answer position, in the original row order.

    Batches longest-first with left padding, so the last position of every row is its answer position.
    """
    import torch

    diffs = np.zeros(len(texts), dtype=np.float64)
    order = np.argsort(-np.asarray(lengths), kind="stable")
    letter_index = torch.tensor(letter_ids)
    for start in range(0, len(order), batch_size):
        rows = order[start: start + batch_size]
        enc = tokenizer([texts[i] for i in rows], add_special_tokens=False, padding=True, return_tensors="pt")
        enc = enc.to(model.device)
        position_ids = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            out = model(**enc, position_ids=position_ids, use_cache=False, logits_to_keep=1)
        letter_logits = out.logits[:, -1, :].float()[:, letter_index.to(out.logits.device)]
        diff = torch.logsumexp(letter_logits[:, 1:], dim=1) - letter_logits[:, 0]
        diffs[rows] = diff.cpu().numpy()
    return diffs


def score_essays(model, tokenizer, prompts, essays, max_length: int, batch_size: int, label_mode: str = LABEL_MODE,
                 include_prompt: bool = INCLUDE_PROMPT, strip_linebreaks: bool = STRIP_LINEBREAKS):
    """The whole scoring path from raw prompt/essay strings: returns (raw logit_diff, rendered texts, n truncated)."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    fitted = [fit_input(tokenizer, p, e, max_length, label_mode, include_prompt, strip_linebreaks)
              for p, e in zip(prompts, essays)]
    texts = [text for text, _, _ in fitted]
    letter_ids = answer_token_ids(tokenizer, label_mode)
    logit_diff = score_texts(model, tokenizer, texts, [n for _, n, _ in fitted], letter_ids, batch_size)
    return logit_diff, texts, sum(truncated for _, _, truncated in fitted)


def load_base(base_model: str, revision: str):
    """Base model in 4-bit NF4 with fp16 compute (Colab T4), entirely on GPU 0, and its tokenizer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        sys.exit("predict.py needs a CUDA GPU (the base model loads in 4-bit with bitsandbytes).")
    tokenizer = AutoTokenizer.from_pretrained(base_model, revision=revision)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model, revision=revision, quantization_config=quantization, dtype=torch.float16, device_map={"": 0}
    )
    return model, tokenizer


def attach_adapter(model, adapter_dir, name: str = "default"):
    """Attach a LoRA adapter with peft and make it the active one (a model may already carry other adapters)."""
    from peft import PeftModel

    if isinstance(model, PeftModel):
        model.load_adapter(str(adapter_dir), adapter_name=name)
        model.set_adapter(name)
    else:
        model = PeftModel.from_pretrained(model, str(adapter_dir), adapter_name=name)
    model.eval()
    return model


def load_model(base_model: str, revision: str, adapter_dir):
    """The base model plus the LoRA adapter in adapter_dir, if given."""
    model, tokenizer = load_base(base_model, revision)
    if adapter_dir is not None:
        model = attach_adapter(model, adapter_dir)
    model.eval()
    return model, tokenizer


def resolve_base_model(args):
    """(base model id, revision, adapter dir or None) from the flags and model-dir/adapter_config.json."""
    adapter_config = Path(args.model_dir) / "adapter_config.json"
    if not args.base_only and not adapter_config.exists():
        sys.exit(f"{adapter_config} not found; extract model.zip there or use --base-only.")
    configured = json.loads(adapter_config.read_text())["base_model_name_or_path"] if adapter_config.exists() else None
    base_model = args.base_model or configured or DEFAULT_BASE_MODEL
    if configured and base_model != configured:
        log(f"warning: --base-model {base_model} differs from adapter_config.json ({configured})")
    revision = args.base_revision or BASE_REVISIONS.get(base_model)
    if revision is None:
        sys.exit(f"No pinned revision for {base_model}; pass --base-revision <commit hash>.")
    return base_model, revision, None if args.base_only else Path(args.model_dir)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", required=True, help="folder with adapter_model.safetensors + adapter_config.json")
    parser.add_argument("--input", required=True, help="CSV with essay_id, prompt_id, prompt, essay")
    parser.add_argument("--output", required=True, help="CSV to write: essay_id, predicted_label, p_ai")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=2048, help="max input tokens; longer essays lose their middle")
    parser.add_argument("--base-only", action="store_true", help="skip the adapter (the before-fine-tuning baseline)")
    parser.add_argument("--base-model", help="override the base model named in adapter_config.json")
    parser.add_argument("--base-revision", help="commit hash for a base model not pinned in BASE_REVISIONS")
    parser.add_argument("--show-input", action="store_true", help="print the first row's rendered input to stderr")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    start = time.perf_counter()
    base_model, revision, adapter_dir = resolve_base_model(args)

    df = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    missing = {"essay_id", "essay"} - set(df.columns)
    if missing:
        sys.exit(f"{args.input} is missing required columns: {sorted(missing)}")
    prompts = df["prompt"] if "prompt" in df.columns else pd.Series([""] * len(df))

    model, tokenizer = load_model(base_model, revision, adapter_dir)

    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    logit_diff, texts, n_truncated = score_essays(
        model, tokenizer, prompts, df["essay"], args.max_length, args.batch_size
    )
    if args.show_input and texts:
        log(f"rendered input for essay_id {df['essay_id'].iloc[0]}:\n{texts[0]}<<END OF INPUT>>")
    calibration = IDENTITY if adapter_dir is None else CALIBRATION
    p_ai = calibrate(logit_diff, calibration)
    if not np.all(np.isfinite(p_ai)):
        raise RuntimeError("non-finite p_ai; check the model outputs (fp16 overflow?)")
    out = pd.DataFrame({
        "essay_id": df["essay_id"],
        "predicted_label": (p_ai >= THRESHOLD).astype(int),
        "p_ai": p_ai,
    })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    peak = f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB" if torch.cuda.is_available() else "n/a"
    log(f"base model {base_model} @ {revision}")
    log(f"adapter {adapter_dir if adapter_dir is not None else 'none (--base-only)'}; label mode {LABEL_MODE}; "
        f"include prompt {INCLUDE_PROMPT}; strip line breaks {STRIP_LINEBREAKS}; calibration {calibration}")
    log(f"GPU {gpu}; peak memory reserved {peak}")
    log(f"{len(out)} rows ({n_truncated} truncated) in {time.perf_counter() - start:.1f} s "
        f"-> {args.output}")


if __name__ == "__main__":
    main()
