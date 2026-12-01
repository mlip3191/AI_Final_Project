"""The rendered input with the real base-model tokenizer (pinned revision; downloads once, no model weights)."""
import pytest

import predict

pytest.importorskip("jinja2")


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    base = predict.DEFAULT_BASE_MODEL
    return AutoTokenizer.from_pretrained(base, revision=predict.BASE_REVISIONS[base])


def test_rendered_input_layout(tokenizer):
    essay = "First paragraph.\r\n\r\nSecond paragraph.\rThird line."
    text = predict.render_input(tokenizer, predict.build_messages("Explain Moore's Law.", essay))
    assert text == (
        "<|im_start|>system\nYou are an expert grader of student writing.<|im_end|>\n"
        "<|im_start|>user\nWriting prompt:\nExplain Moore's Law.\n\n"
        "Essay:\n<essay>\nFirst paragraph.\n\nSecond paragraph.\nThird line.\n</essay>\n\n"
        f"{predict.QUESTIONS['binary']}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_answer_tokens_follow_template_without_space(tokenizer):
    assert predict.answer_token_ids(tokenizer, "binary") == tokenizer.convert_tokens_to_ids(["A", "B"])
    assert predict.answer_token_ids(tokenizer, "3class") == tokenizer.convert_tokens_to_ids(["A", "B", "C"])


def test_missing_values_become_empty(tokenizer):
    messages = predict.build_messages(float("nan"), None)
    assert "Writing prompt:\n\n\nEssay:\n<essay>\n\n</essay>" in messages[1]["content"]
