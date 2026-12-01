"""Score saved LoRA adapters with predict.py's own loading and scoring code, in a fresh process.

train.py runs this after training so validation numbers come from the submission's code path, not from the
Unsloth-patched training process. It loads the 4-bit base once, attaches each adapter in turn, and writes one
raw logit_diff column per adapter (named after the adapter's folder, e.g. epoch_1), plus a JSON file with the
GPU, peak memory and time.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict  # noqa: E402


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--adapters", nargs="+", required=True, help="adapter folders to score, in order")
    parser.add_argument("--input", required=True, help="CSV with essay_id, prompt, essay")
    parser.add_argument("--output", required=True, help="CSV to write: essay_id plus one column per adapter")
    parser.add_argument("--label-mode", default=predict.LABEL_MODE, choices=sorted(predict.LETTERS))
    parser.add_argument("--no-prompt", action="store_true", help="leave the writing prompt out of the input")
    parser.add_argument("--strip-linebreaks", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=2048)
    args = parser.parse_args(argv)

    import torch

    start = time.perf_counter()
    df = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    fmt = {"label_mode": args.label_mode, "include_prompt": not args.no_prompt, "strip_linebreaks": args.strip_linebreaks}
    model, tokenizer = predict.load_base(args.base_model, args.revision)
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    scores = df[["essay_id"]].copy()
    for adapter in args.adapters:
        name = Path(adapter).name
        model = predict.attach_adapter(model, adapter, name)
        logit_diff, _, _ = predict.score_essays(
            model, tokenizer, df["prompt"], df["essay"], args.max_length, args.batch_size, **fmt
        )
        scores[name] = logit_diff
        print(f"[score_checkpoints] scored {len(df)} rows with {adapter}", file=sys.stderr, flush=True)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output, index=False)
    meta = {
        "gpu": torch.cuda.get_device_name(0) if cuda else "none (CPU)",
        "peak_mem_gib": torch.cuda.max_memory_reserved() / 2**30 if cuda else None,
        "seconds": time.perf_counter() - start,
        "rows": len(df),
        "adapters": args.adapters,
        "input_format": fmt,
    }
    Path(args.output).with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
