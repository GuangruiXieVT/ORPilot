"""Anthropic responses can contain non-text blocks before the answer."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from orpilot.llm.anthropic import AnthropicLLM


@pytest.mark.parametrize("kinds,expected", [
    (["thinking", "text", "redacted_thinking", "text"], "answeranswer"),
    (["text"], "answer"),
    (["thinking"], ""),
    ([], ""),
])
def test_chat_extracts_only_text(kinds, expected):
    llm = AnthropicLLM(api_key="test")
    llm._client = Mock()
    blocks = [SimpleNamespace(type=kind, **({"text": "answer"} if kind == "text" else {}))
              for kind in kinds]
    llm._client.messages.create.return_value = SimpleNamespace(
        content=blocks, usage=SimpleNamespace(input_tokens=10, output_tokens=20),
    )
    assert llm.chat([{"role": "user", "content": "Solve"}]) == expected
    assert llm.get_usage() == {"input_tokens": 10, "output_tokens": 20}
