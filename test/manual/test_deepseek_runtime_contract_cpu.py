"""CPU regression checks against the pinned real checkpoint tokenizer."""
import copy
import importlib.util
import os
from pathlib import Path

import pytest
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "runtime_recipe", ROOT / "python/sglang/srt/parser/deepseek_recipe_renderer.py"
)
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)


@pytest.fixture
def recipe():
    tokenizer_file = os.environ.get("DEEPSEEK_CONTRACT_TOKENIZER")
    if not tokenizer_file:
        pytest.skip("set DEEPSEEK_CONTRACT_TOKENIZER to the real V4.1 tokenizer")
    tokenizer = Tokenizer.from_file(tokenizer_file)
    return renderer.DeepSeekRecipe("dsv41", tokenizer), tokenizer


def test_history_control_and_request_isolation(recipe):
    encoder, tokenizer = recipe
    body = {
        "thinking": True,
        "reasoning_effort": "max",
        "messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "answer", "reasoning_content": "HISTORY_SENTINEL"},
            {"role": "user", "content": "second"},
        ],
    }
    unchanged = encoder.encode(copy.deepcopy(body))
    body["chat_template_kwargs"] = {"clear_thinking": False}
    kept = encoder.encode(copy.deepcopy(body))
    body["chat_template_kwargs"]["clear_thinking"] = True
    cleared = encoder.encode(copy.deepcopy(body))
    assert "HISTORY_SENTINEL" in tokenizer.decode(kept, skip_special_tokens=False)
    assert "HISTORY_SENTINEL" not in tokenizer.decode(cleared, skip_special_tokens=False)
    del body["chat_template_kwargs"]
    assert encoder.encode(copy.deepcopy(body)) == unchanged


def test_current_tool_round_reasoning_is_kept(recipe):
    encoder, tokenizer = recipe
    body = {
        "thinking": True,
        "reasoning_effort": "max",
        "chat_template_kwargs": {"clear_thinking": True},
        "tools": [{"type": "function", "function": {"name": "Read", "parameters": {"type": "object"}}}],
        "messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "answer", "reasoning_content": "OLD_SENTINEL"},
            {"role": "user", "content": "read a file"},
            {"role": "assistant", "content": "", "reasoning_content": "CURRENT_SENTINEL",
             "tool_calls": [{"id": "call1", "type": "function", "function": {"name": "Read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call1", "content": "file content"},
        ],
    }
    text = tokenizer.decode(encoder.encode(body), skip_special_tokens=False)
    assert "OLD_SENTINEL" not in text
    assert "CURRENT_SENTINEL" in text
