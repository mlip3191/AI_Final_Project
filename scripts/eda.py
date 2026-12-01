"""Exploratory analysis of the train pool only (docs/PLAN.md Phase 1). Never reads test.csv.

Saves figures to results/figures/ and summary numbers to results/eda_summary.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, plotting  # noqa: E402
from src.data import line_break_count, load_trainpool, normalize_newlines, word_count  # noqa: E402

plt = plotting.plt
MAX_SEQ_LENGTH = 2048  # planned training/inference max length (docs/PLAN.md §3)


def token_lengths(texts: pd.Series) -> np.ndarray:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL, revision=config.BASE_REVISION)
    return np.array([len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts])


def plot_label_by_prompt(pool: pd.DataFrame) -> None:
    counts = pd.crosstab(pool["prompt_id"], pool["label"]).reindex(columns=config.LABELS, fill_value=0)
    counts = counts.loc[sorted(counts.index, key=int)]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bottom = np.zeros(len(counts))
    for label in config.LABELS:
        ax.bar(counts.index, counts[label], 0.6, bottom=bottom, label=label,
               color=plotting.LABEL_COLORS[label], edgecolor=plotting.SURFACE, linewidth=1.5)
        bottom += counts[label].values
    for x, total in zip(counts.index, bottom):
        ax.text(x, total + 0.8, f"{int(total)}", ha="center", va="bottom", color=plotting.INK_SECONDARY)
    ax.set_title("Essays per writing prompt, by label (train pool)")
    ax.set_xlabel("prompt_id")
    ax.set_ylabel("essays")
    ax.set_ylim(0, bottom.max() * 1.12)
    ax.legend(ncols=3, loc="upper left", bbox_to_anchor=(0, -0.18))
    plotting.save(fig, "label_by_prompt.png")


def plot_by_label(pool: pd.DataFrame, column: str, bins, title: str, xlabel: str, filename: str, describe) -> None:
    fig, axes = plt.subplots(len(config.LABELS), 1, figsize=(7, 5.4), sharex=True, sharey=True)
    for ax, label in zip(axes, config.LABELS):
        values = pool.loc[pool["label"] == label, column]
        ax.hist(values, bins=bins, color=plotting.LABEL_COLORS[label], rwidth=0.85)
        ax.set_title(f"{label} (n={len(values)}): {describe(values)}", fontsize=9, fontweight="normal")
        ax.set_ylabel("essays")
    axes[-1].set_xlabel(xlabel)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=plotting.INK)
    fig.tight_layout()
    plotting.save(fig, filename)


def plot_token_lengths(tokens: np.ndarray, p99: float) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(tokens, bins=40, color=plotting.SINGLE_SERIES, rwidth=0.85)
    top = ax.get_ylim()[1]
    markers = [(p99, f"99th pct {p99:.0f} ", "right"), (tokens.max(), f" max {tokens.max()}", "left"),
               (MAX_SEQ_LENGTH, f" max_length {MAX_SEQ_LENGTH}", "left")]
    for x, text, align in markers:
        ax.axvline(x, color=plotting.INK_SECONDARY, linewidth=1, linestyle="--")
        ax.text(x, top * 0.97, text, va="top", ha=align, color=plotting.INK_SECONDARY)
    ax.set_xlim(0, MAX_SEQ_LENGTH * 1.15)
    ax.set_title(f"Essay length in {config.BASE_MODEL.split('/')[-1]} tokens (train pool)")
    ax.set_xlabel("tokens per essay (essay text only, before the chat template)")
    ax.set_ylabel("essays")
    plotting.save(fig, "token_length.png")


def main() -> None:
    plotting.apply_style()
    pool = load_trainpool()
    pool["words"] = pool["essay"].map(word_count)
    pool["line_breaks"] = pool["essay"].map(line_break_count)
    print(f"Tokenizing {len(pool)} essays with {config.BASE_MODEL}@{config.BASE_REVISION[:8]} ...")
    pool["tokens"] = token_lengths(pool["essay"].map(normalize_newlines))
    p99 = float(np.percentile(pool["tokens"], 99))

    plot_label_by_prompt(pool)
    plot_by_label(pool, "words", np.arange(pool["words"].min() // 25 * 25, pool["words"].max() + 25, 25),
                  "Word count by label (train pool)", "words per essay", "word_count_by_label.png",
                  lambda v: f"mean {v.mean():.0f}, sd {v.std():.0f}")
    plot_by_label(pool, "line_breaks", np.arange(-0.5, pool["line_breaks"].max() + 1.5, 1),
                  "Line breaks by label (train pool)", "line breaks per essay (\\r\\n normalized to \\n)",
                  "line_breaks_by_label.png",
                  lambda v: f"{(v == 0).mean():.0%} have none, mean {v.mean():.1f}")
    plot_token_lengths(pool["tokens"].values, p99)

    by_label = {}
    for label in config.LABELS:
        rows = pool[pool["label"] == label]
        by_label[label] = {
            "n": len(rows),
            "words_mean": round(rows["words"].mean(), 1),
            "words_sd": round(rows["words"].std(), 1),
            "words_min": int(rows["words"].min()),
            "words_max": int(rows["words"].max()),
            "line_breaks_mean": round(rows["line_breaks"].mean(), 2),
            "line_breaks_median": float(rows["line_breaks"].median()),
            "share_no_line_breaks": round((rows["line_breaks"] == 0).mean(), 3),
            "tokens_mean": round(rows["tokens"].mean(), 1),
            "tokens_max": int(rows["tokens"].max()),
        }
    summary = {
        "source": "data/splits/trainpool.csv",
        "n_essays": len(pool),
        "binary_label_share_ai": round(pool["binary_label"].mean(), 3),
        "by_label": by_label,
        "tokens": {
            "tokenizer": config.BASE_MODEL,
            "revision": config.BASE_REVISION,
            "counted": "essay text only, newlines normalized, no special tokens or chat template",
            "max": int(pool["tokens"].max()),
            "p99": round(p99, 1),
            "mean": round(pool["tokens"].mean(), 1),
            "n_over_max_length": int((pool["tokens"] > MAX_SEQ_LENGTH).sum()),
        },
        "figures": ["label_by_prompt.png", "word_count_by_label.png", "line_breaks_by_label.png", "token_length.png"],
    }
    out = config.RESULTS_DIR / "eda_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")

    print(pd.DataFrame(by_label).T.to_string())
    print(f"\nTokens: max {summary['tokens']['max']}, 99th percentile {p99:.0f}, mean {summary['tokens']['mean']}")
    print(f"Wrote {out.relative_to(config.REPO_ROOT)} and {len(summary['figures'])} figures to results/figures/.")


if __name__ == "__main__":
    main()
