"""Phase 6: submission/prompt_examples.jsonl, one complete model input per original class (docs/PLAN.md Prompt 6).

    python scripts/make_prompt_examples.py

Picks one train-pool essay per 3-class label (seed from configs/final.yaml) and records exactly what predict.py
feeds the model: the message list from predict.build_messages and the string from predict.fit_input, rendered with
the base model's own tokenizer at its pinned revision. Each line is {"essay_id", "label", "messages", "prompt"}.
The reference label sits beside the input, never inside it, and the script asserts that. Train-pool essays, not
test essays, so test.csv keeps exactly the readers CLAUDE.md allows.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict  # noqa: E402
from src import config  # noqa: E402
from src.data import load_trainpool  # noqa: E402

OUTPUT = config.REPO_ROOT / "submission" / "prompt_examples.jsonl"
FINAL_CONFIG = config.REPO_ROOT / "configs" / "final.yaml"
MAX_LENGTH = 2048  # predict.py's --max-length default


def pick_essays(pool: pd.DataFrame, seed: int) -> pd.DataFrame:
    """One essay per label, in config.LABELS order. Sorting first makes the draw independent of file order."""
    rows = pool.sort_values("essay_id", kind="stable")
    return pd.concat([rows[rows["label"] == label].sample(n=1, random_state=seed) for label in config.LABELS])


def build_record(tokenizer, row) -> dict:
    messages = predict.build_messages(row.prompt, row.essay)
    text, _, truncated = predict.fit_input(tokenizer, row.prompt, row.essay, MAX_LENGTH)
    if truncated or text != predict.render_input(tokenizer, messages):
        raise ValueError(f"essay {row.essay_id}: the messages are not the complete model input")
    model_input = " ".join([text] + [message["content"] for message in messages]).lower()
    leaked = [label for label in config.LABELS if label.lower() in model_input]
    if leaked:
        raise ValueError(f"essay {row.essay_id}: the model input contains the label name(s) {leaked}")
    return {"essay_id": row.essay_id, "label": row.label, "messages": messages, "prompt": text}


def main(argv=None) -> list:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    base = predict.DEFAULT_BASE_MODEL
    tokenizer = AutoTokenizer.from_pretrained(base, revision=predict.BASE_REVISIONS[base])
    seed = yaml.safe_load(FINAL_CONFIG.read_text())["seed"]
    records = [build_record(tokenizer, row) for row in pick_essays(load_trainpool(), seed).itertuples()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                           encoding="utf-8")
    for record in records:
        print(f"{record['label']:22} essay {record['essay_id']}: "
              f"{predict.count_tokens(tokenizer, record['prompt'])} tokens")
    print(f"Wrote {len(records)} records to {args.output}")
    return records


if __name__ == "__main__":
    main()
