"""Offline regression tests for ingestion repair and response diagnostics."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from orpilot.benchmark.ingestor import TextIngestor
from orpilot.llm.openai import OpenAILLM


VALID = json.dumps({
    "problem": {"title": "Inventory", "objective": "maximize"},
    "tables": {"prices": [{"month": 1, "price": 8}]},
})


@pytest.mark.parametrize("bad", [
    "", "not JSON", "[]", "null", "{}",
    '{"problem": null, "tables": {}}',
    '{"problem": {}, "tables": {"prices": [1]}}',
    '{"problem": {"objective": null}, "tables": {}}',
    '{"problem": {"constraints": "wrong"}, "tables": {}}',
    '{"problem": {"constraints": [1]}, "tables": {}}',
])
def test_invalid_response_repaired(bad):
    llm = Mock()
    llm.chat.side_effect = [bad, VALID]
    problem, tables = TextIngestor().ingest("Original problem", llm)
    assert problem.title == "Inventory"
    assert tables["prices"][0]["price"] == 8
    assert llm.chat.call_count == 2
    messages = llm.chat.call_args.args[0]
    assert messages[1]["content"] == "Original problem"
    assert "previous extraction could not be parsed" in messages[-1]["content"]


def test_recovery_on_third_attempt():
    llm = Mock()
    llm.chat.side_effect = ["", "broken", VALID]
    TextIngestor().ingest("Original problem", llm)
    assert llm.chat.call_count == 3
    assert "broken" in llm.chat.call_args.args[0][-1]["content"]


def test_stops_after_three_failures(caplog):
    llm = Mock()
    llm.chat.return_value = ""
    with pytest.raises(ValueError, match="failed after 3 attempts") as exc:
        TextIngestor().ingest("Original problem", llm)
    assert "[empty response]" in str(exc.value)
    assert llm.chat.call_count == 3
    assert "attempt 3/3" in caplog.text


def test_valid_fenced_response_needs_one_call():
    llm = Mock()
    llm.chat.return_value = "```json\n" + VALID + "\n```"
    TextIngestor().ingest("Original problem", llm)
    assert llm.chat.call_count == 1


def test_provider_errors_are_not_ingestion_retries():
    llm = Mock()
    llm.chat.side_effect = RuntimeError("API failed")
    with pytest.raises(RuntimeError, match="API failed"):
        TextIngestor().ingest("Original problem", llm)
    assert llm.chat.call_count == 1


@pytest.mark.parametrize("content,finish_reason", [(None, "length"), ("partial", "length"), (None, "stop")])
def test_empty_or_truncated_answer_diagnostics(content, finish_reason, caplog):
    llm = OpenAILLM(model="deepseek-reasoner", api_key="test", base_url="https://example.invalid")
    llm._client = Mock()
    llm._client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=16384),
    )
    assert llm.chat([{"role": "user", "content": "Extract data"}]) == (content or "")
    assert f"finish_reason={finish_reason}" in caplog.text
    assert "completion_tokens=16384" in caplog.text
    assert "max_tokens=16384" in caplog.text
