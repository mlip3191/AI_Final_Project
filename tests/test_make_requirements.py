"""scripts/make_requirements.py: exact pins from the final runtime's freeze, and its refusals."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_requirements.py"
spec = importlib.util.spec_from_file_location("make_requirements", SCRIPT)
make_requirements = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_requirements)

RUNTIME = "Python 3.13.16\nTesla T4, 580.82.07\n"
NAMES = [name for names in make_requirements.PACKAGES.values() for name in names]


def freeze(torch="2.14.1+cu130", drop=()):
    versions = {name: torch if name == "torch" else "1.0" for name in NAMES if name not in drop}
    lines = [f"{name.replace('_', '-')}=={version}" for name, version in versions.items()]
    return "\n".join(lines + ["google-colab @ file:///colabtools/dist/google_colab-1.0.0.tar.gz"]) + "\n"


def test_pins_are_exact_and_a_cuda_torch_gets_its_wheel_index():
    lines = make_requirements.render(make_requirements.parse_freeze(freeze()), RUNTIME).splitlines()
    pins = [line for line in lines if "==" in line]
    assert len(pins) == len(NAMES) and "torch==2.14.1+cu130" in pins
    assert "unsloth-zoo==1.0" in pins  # spelled as frozen; unsloth_zoo and unsloth-zoo are one package
    assert "--extra-index-url https://download.pytorch.org/whl/cu130" in lines
    assert "# They ran under Python 3.13.16 on a Tesla T4 (driver 580.82.07)." in lines
    assert not any("google-colab" in line for line in lines)


def test_a_cpu_torch_needs_no_extra_index():
    text = make_requirements.render(make_requirements.parse_freeze(freeze(torch="2.14.1")), RUNTIME)
    assert "torch==2.14.1\n" in text and "--extra-index-url" not in text


def test_a_package_missing_from_the_freeze_is_an_error():
    with pytest.raises(KeyError, match="trl"):
        make_requirements.render(make_requirements.parse_freeze(freeze(drop=["trl"])), RUNTIME)


def test_a_freeze_from_another_runtime_is_refused():
    pins = make_requirements.parse_freeze(freeze())
    with pytest.raises(ValueError, match="not from the runtime"):
        make_requirements.check_same_runtime(pins, {"torch": "2.14.1+cu130", "unsloth": "2026.11.12"})


def test_the_submitted_requirements_are_the_final_runtime():
    pins = make_requirements.parse_freeze(make_requirements.FREEZE.read_text())
    make_requirements.check_same_runtime(pins, make_requirements.recorded_versions())
    expected = make_requirements.render(pins, make_requirements.RUNTIME.read_text())
    assert make_requirements.OUTPUT.read_text() == expected
