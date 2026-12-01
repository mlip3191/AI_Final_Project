"""scripts/calibrate.py: fitting, cross-fitting and the keep-only-if-it-helps rule, on synthetic predictions."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import predict
from src import metrics

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "calibrate.py"
spec = importlib.util.spec_from_file_location("calibrate", SCRIPT)
calibrate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibrate)


def test_bias_moves_the_cut_to_the_best_balanced_accuracy():
    x = np.array([-2.0, -1.5, -1.0, -0.5, 0.5, 0.6, 1.0, 1.5, 2.0, 2.5])
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])  # the human at 0.5 is called AI without calibration
    constants = calibrate.fit_bias(x, y)
    assert constants == {"a": 1.0, "b": pytest.approx(-0.55)}
    assert metrics.balanced_accuracy(y, metrics.predict_labels(predict.calibrate(x, constants))) == 1.0


def test_platt_targets_balanced_accuracy_not_the_majority_class():
    rng = np.random.default_rng(0)
    y = np.array([0] * 100 + [1] * 300)
    x = np.where(y == 1, rng.normal(1.0, 1.0, 400), rng.normal(-1.0, 1.0, 400))
    p_ai = predict.calibrate(x, calibrate.fit_platt(x, y))
    share_ai = metrics.predict_labels(p_ai).mean()
    assert share_ai < 0.7  # an unweighted fit would lean towards the 75% AI prior


def test_cross_fit_never_uses_a_fold_to_calibrate_itself():
    df = pd.DataFrame({"cv_fold": [0, 0, 1, 1], "logit_diff": [0.0, 1.0, 2.0, 3.0], "binary_label": [0, 1, 0, 1]})
    seen = []

    def fit(x, y):
        seen.append(sorted(x))
        return {"a": 1.0, "b": 0.0}

    calibrate.cross_fit(df, fit)
    assert seen == [[2.0, 3.0], [0.0, 1.0]]


@pytest.mark.parametrize("bas, expected", [((0.80, 0.80, 0.79), "none"), ((0.80, 0.85, 0.85), "bias"),
                                           ((0.80, 0.81, 0.83), "platt")])
def test_calibration_is_kept_only_if_it_raises_cross_fitted_balanced_accuracy(bas, expected):
    cross = {name: {"balanced_accuracy": ba} for name, ba in zip(["none", "bias", "platt"], bas)}
    assert calibrate.choose(cross) == expected
