import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# A tiny random Qwen3 (hybrid-thinking chat template) that stands in for the 4-bit base model on CPU.
TINY_MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"
TINY_REVISION = "92ee0a3c801d3ffbec16626c3b9f5fe60e778253"


@pytest.fixture(scope="session")
def tiny():
    torch = pytest.importorskip("torch")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TINY_MODEL, revision=TINY_REVISION)
    model = AutoModelForCausalLM.from_pretrained(TINY_MODEL, revision=TINY_REVISION, dtype=torch.float32)
    model.eval()
    return model, tokenizer
