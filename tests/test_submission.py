"""The files in submission/ stay identical to the code that produced the results."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_submitted_predict_is_the_root_predict():
    assert (ROOT / "submission" / "predict.py").read_bytes() == (ROOT / "predict.py").read_bytes()
