"""The files in submission/ stay identical to the code that produced the results."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_submitted_predict_is_the_root_predict():
    assert (ROOT / "submission" / "predict.py").read_bytes() == (ROOT / "predict.py").read_bytes()


def test_submitted_notebook_ran_the_generated_code_without_errors():
    """The executed copy's markdown may gain your writing; its code cells must be the generated ones, all run."""
    def code(path):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        return [cell for cell in cells if cell["cell_type"] == "code" and "".join(cell["source"]).strip()]

    executed, generated = code(ROOT / "submission" / "submission.ipynb"), code(ROOT / "notebooks" / "submission.ipynb")
    assert ["".join(cell["source"]) for cell in executed] == ["".join(cell["source"]) for cell in generated]
    assert all(cell["execution_count"] for cell in executed)
    assert not [output for cell in executed for output in cell["outputs"] if output["output_type"] == "error"]


def test_submitted_notebook_has_no_todo_left():
    cells = json.loads((ROOT / "submission" / "submission.ipynb").read_text(encoding="utf-8"))["cells"]
    assert not [i for i, cell in enumerate(cells) if "TODO (your words)" in "".join(cell["source"])]
