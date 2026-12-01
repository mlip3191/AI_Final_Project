"""Phase 5 step 1: fit the calibration predict.py applies on top of the fine-tuned adapter (docs/PLAN.md Phase 5).

    python scripts/calibrate.py

Uses only the 5-fold CV out-of-fold predictions of the winning config at the chosen epoch, never test.csv.
p_ai = sigmoid(a * logit_diff + b), and predicted_label = 1 iff p_ai >= 0.5. Two candidates:

- bias: a = 1, b = -t, where t is the logit-difference cut that maximizes balanced accuracy;
- platt: logistic regression of the label on the logit difference with class-balanced weights, so its 0.5 cut
  targets balanced accuracy rather than raw accuracy.

Each candidate is judged by cross-fitting: fit on four folds' predictions, apply to the fifth, rotate, then score
all of them. A candidate is kept only if its cross-fitted balanced accuracy beats no calibration; the kept one is
then refit on all the predictions. Monotone calibration leaves AUC unchanged.

Writes results/calibration.json and results/calibration.md, appends one row per candidate to
results/experiments.csv, and prints the CALIBRATION line for predict.py.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict  # noqa: E402
from src import config, experiment_log, metrics  # noqa: E402
from src.data import load_trainpool  # noqa: E402

OOF_DIR = config.RESULTS_DIR / "oof"
JSON_OUT = config.RESULTS_DIR / "calibration.json"
MD_OUT = config.RESULTS_DIR / "calibration.md"
IDENTITY = predict.IDENTITY
CLASS_NAMES = {"Human-Written": "humans cleared", "Human-and-AI-Written": "mixed caught",
               "AI-Written": "fully AI caught"}


def load_oof(config_name: str, scheme: str, epoch: int, pool: pd.DataFrame) -> pd.DataFrame:
    """Out-of-fold logit differences of one config over every fold of a scheme, joined to the train pool."""
    paths = sorted(OOF_DIR.glob(f"{config_name}-{scheme}[0-9]-*-e{epoch}.csv"))
    if not paths:
        raise FileNotFoundError(f"no {scheme} out-of-fold predictions for {config_name} epoch {epoch} in {OOF_DIR}")
    df = pd.concat([pd.read_csv(path, dtype={"essay_id": str}) for path in paths], ignore_index=True)
    if not (df["essay_id"].is_unique and set(df["essay_id"]) == set(pool["essay_id"])):
        raise RuntimeError(f"{config_name} {scheme}: out-of-fold predictions must cover the train pool exactly once")
    return df.merge(pool, on="essay_id")


def fit_none(x: np.ndarray, y: np.ndarray) -> dict:
    return dict(IDENTITY)


def fit_bias(x: np.ndarray, y: np.ndarray) -> dict:
    """a = 1 and b = -t, with t in the middle of the longest run of cuts that maximize balanced accuracy."""
    values = np.unique(x)
    cuts = np.concatenate([[values[0] - 1], (values[:-1] + values[1:]) / 2, [values[-1] + 1]])
    ba = np.array([metrics.balanced_accuracy(y, (x >= cut).astype(int)) for cut in cuts])
    best = np.flatnonzero(np.isclose(ba, ba.max()))
    runs = np.split(best, np.flatnonzero(np.diff(best) > 1) + 1)
    run = max(runs, key=lambda r: (len(r), -abs(cuts[r].mean())))  # ties: the run nearest no shift
    return {"a": 1.0, "b": float(-(cuts[run[0]] + cuts[run[-1]]) / 2)}


def fit_platt(x: np.ndarray, y: np.ndarray) -> dict:
    model = LogisticRegression(class_weight="balanced", C=np.inf, max_iter=1000).fit(x.reshape(-1, 1), y)
    return {"a": float(model.coef_[0, 0]), "b": float(model.intercept_[0])}


METHODS = {"none": fit_none, "bias": fit_bias, "platt": fit_platt}


def cross_fit(df: pd.DataFrame, fit) -> np.ndarray:
    """Calibrated p_ai for every row, each from constants fit on the other CV folds' predictions."""
    p_ai = np.empty(len(df))
    for fold in sorted(df["cv_fold"].unique()):
        held = (df["cv_fold"] == fold).to_numpy()
        constants = fit(df.loc[~held, "logit_diff"].to_numpy(), df.loc[~held, "binary_label"].to_numpy())
        p_ai[held] = predict.calibrate(df.loc[held, "logit_diff"].to_numpy(), constants)
    return p_ai


def evaluate(df: pd.DataFrame, p_ai: np.ndarray) -> dict:
    y_pred = metrics.predict_labels(p_ai)
    by_label = metrics.accuracy_by_group(df["binary_label"], y_pred, df["label"])
    return {**metrics.binary_metrics(df["binary_label"], p_ai), "share_predicted_ai": float(y_pred.mean()),
            **{CLASS_NAMES[label]: share for label, share in by_label.items()}}


def choose(cross: dict) -> str:
    """The candidate with the largest cross-fitted balanced-accuracy gain over none; none if neither gains."""
    gains = {m: cross[m]["balanced_accuracy"] - cross["none"]["balanced_accuracy"] for m in ("bias", "platt")}
    best = max(gains, key=lambda m: (gains[m], m == "bias"))  # a tie goes to the simpler bias shift
    return best if gains[best] > 0 else "none"


def write_note(result: dict, path: Path) -> None:
    def row(name, m):
        return (f"| {name} | {m['auc']:.3f} | {m['balanced_accuracy']:.3f} | {m['macro_f1']:.3f} | "
                f"{m['humans cleared']:.0%} | {m['mixed caught']:.0%} | {m['fully AI caught']:.0%} | "
                f"{m['share_predicted_ai']:.0%} |")

    header = ("| Calibration | AUC | BA | Macro-F1 | Humans cleared | Mixed caught | Fully AI caught | "
              "Predicted AI |\n|---|---|---|---|---|---|---|---|")
    cands, chosen = result["candidates"], result["chosen"]
    final = result["CALIBRATION"]
    lopo = result["lopo_check"]
    gain = cands[chosen]["cross_fitted"]["balanced_accuracy"] - cands["none"]["cross_fitted"]["balanced_accuracy"]
    lines = [
        "# Calibration (Phase 5 step 1)",
        "",
        f"Generated by `scripts/calibrate.py` from the {result['n']} 5-fold CV out-of-fold predictions of "
        f"`{result['config']}` at epoch {result['epoch']} (each essay scored by the fold model that never trained "
        "on it). The test set was not read. `predict.py` turns the A/B logit difference into "
        "`p_ai = sigmoid(a * logit_diff + b)` and predicts AI when `p_ai >= 0.5`.",
        "",
        "## Candidates, cross-fitted",
        "",
        "Each candidate was fit on four folds' predictions and applied to the fifth, rotating through all five, so "
        "these scores are on predictions its constants never saw. A bias tuned to maximize balanced accuracy always "
        "looks better on the predictions it was tuned on; this check removes that optimism.",
        "",
        header,
        *(row(name, cands[name]["cross_fitted"]) for name in METHODS),
        "",
        "Constants fit on all predictions, and the same metrics in-sample:",
        "",
        "| Calibration | a | b | In-sample BA |",
        "|---|---|---|---|",
        *(f"| {name} | {cands[name]['constants']['a']:.4f} | {cands[name]['constants']['b']:.4f} | "
          f"{cands[name]['in_sample']['balanced_accuracy']:.3f} |" for name in METHODS),
        "",
        "## Choice",
        "",
        (f"**{chosen}**: cross-fitted balanced accuracy {cands[chosen]['cross_fitted']['balanced_accuracy']:.3f} "
         f"against {cands['none']['cross_fitted']['balanced_accuracy']:.3f} uncalibrated "
         f"({gain:+.3f})."
         if chosen != "none" else
         "**none**: neither candidate raised cross-fitted balanced accuracy, so predict.py keeps the identity."),
        f"`predict.py` uses `CALIBRATION = {json.dumps(final)}` with the adapter; "
        "`--base-only` stays uncalibrated, since these constants describe the fine-tuned model's scores.",
        "",
        "## Check on unseen prompts",
        "",
        f"The same constants applied to the {result['config']} leave-one-prompt-out predictions (different fold "
        "models, each essay's prompt unseen in training; not used for the choice):",
        "",
        header,
        row("none", lopo["none"]),
        row(chosen, lopo["chosen"]),
        "",
        "## Caveat",
        "",
        "The submitted adapter is retrained on all 336 train-pool essays, while these constants come from fold "
        "models trained on about 269. Its logit scale may shift a little, so the calibrated threshold is a "
        "well-founded estimate, not an exact optimum. It is fixed before the test set is opened and is not "
        "revisited afterwards.",
        "",
    ]
    path.write_text("\n".join(lines))


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="4a-qwen3-4b", help="config name of the winning step 4h runs")
    parser.add_argument("--epoch", type=int, default=3)
    parser.add_argument("--no-log", action="store_true", help="don't append rows to results/experiments.csv")
    args = parser.parse_args(argv)

    pool = load_trainpool()
    cv = load_oof(args.config, "cv", args.epoch, pool)
    x, y = cv["logit_diff"].to_numpy(), cv["binary_label"].to_numpy()
    candidates = {}
    for name, fit in METHODS.items():
        constants = fit(x, y)
        candidates[name] = {"constants": constants, "cross_fitted": evaluate(cv, cross_fit(cv, fit)),
                            "in_sample": evaluate(cv, predict.calibrate(x, constants))}
    chosen = choose({name: c["cross_fitted"] for name, c in candidates.items()})
    final = candidates[chosen]["constants"]
    lopo = load_oof(args.config, "lopo", args.epoch, pool)
    result = {
        "config": args.config, "epoch": args.epoch, "n": len(cv), "candidates": candidates, "chosen": chosen,
        "CALIBRATION": final,
        "lopo_check": {"none": evaluate(lopo, predict.calibrate(lopo["logit_diff"].to_numpy(), IDENTITY)),
                       "chosen": evaluate(lopo, predict.calibrate(lopo["logit_diff"].to_numpy(), final))},
    }
    JSON_OUT.write_text(json.dumps(result, indent=2) + "\n")
    write_note(result, MD_OUT)

    if not args.no_log:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = predict.DEFAULT_BASE_MODEL
        for name in ("bias", "platt"):
            cand = candidates[name]
            experiment_log.append_experiment({
                "run_id": f"calibration-{name}-{args.config}-e{args.epoch}-{stamp}",
                "date": datetime.now().isoformat(timespec="seconds"),
                "git_commit": experiment_log.git_commit(),
                "approach": "calibration",
                "base_model": base,
                "base_revision": predict.BASE_REVISIONS[base],
                "config": json.dumps({"method": name, "source": f"{args.config} epoch {args.epoch}",
                                      "constants_fit_on_all": cand["constants"]}),
                "seed": "n/a (deterministic)",
                "gpu": "none (CPU)",
                "peak_mem_gib": "",
                "train_minutes": 0,
                "split_scheme": f"trainpool 5-fold CV out-of-fold predictions ({len(cv)}), cross-fitted by fold",
                **{m: round(cand["cross_fitted"][m], 4) for m in ("auc", "balanced_accuracy", "macro_f1")},
                "notes": (f"{'kept' if name == chosen else 'not kept'}; uncalibrated cross-fitted BA "
                          f"{candidates['none']['cross_fitted']['balanced_accuracy']:.3f}; in-sample BA "
                          f"{cand['in_sample']['balanced_accuracy']:.3f}; detail in results/calibration.md"),
            })

    for name, cand in candidates.items():
        m = cand["cross_fitted"]
        print(f"{name:>5}: cross-fitted AUC {m['auc']:.3f} BA {m['balanced_accuracy']:.3f} F1 {m['macro_f1']:.3f} "
              f"| humans cleared {m['humans cleared']:.0%} | constants {cand['constants']}")
    print(f"\nChosen: {chosen}. For predict.py:\nCALIBRATION = {json.dumps(final)}")
    print(f"Wrote {JSON_OUT} and {MD_OUT}")
    return result


if __name__ == "__main__":
    main()
