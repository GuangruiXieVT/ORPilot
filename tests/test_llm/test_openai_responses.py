"""Offline tests for Luna tool calls using Responses with reasoning."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from orpilot.llm.base import ToolDefinition
from orpilot.llm.openai import OpenAILLM


TOOL = ToolDefinition(name="compute", description="Compute data", parameters={"type": "object", "properties": {}})


def item(**fields):
    obj = SimpleNamespace(**fields)
    obj.model_dump = lambda **kwargs: fields.copy()
    return obj


def reply(arguments='{}', status="completed"):
    return SimpleNamespace(
        output=[
            item(type="reasoning", id="reason1", summary=[], encrypted_content="opaque"),
            item(type="function_call", id="fc1", call_id="call1", name="compute", arguments=arguments),
        ],
        output_text="", status=status, incomplete_details={"reason": "max_output_tokens"},
        usage=SimpleNamespace(input_tokens=10, output_tokens=20),
    )


def client():
    llm = OpenAILLM(model="gpt-6-luna", api_key="test", max_tokens=32768,
                    base_url="https://api.openai.com/v1")
    llm._client = Mock()
    return llm


def test_tool_round_trip_preserves_reasoning_and_call_ids():
    llm = client()
    llm._client.responses.create.return_value = reply()
    messages = [{"role": "user", "content": "Compute"}]
    result = llm.chat_with_tools(messages, [TOOL])
    assert result.tool_calls[0].id == "call1"
    assert result.tool_calls[0].arguments == {}
    extended = llm.extend_messages(messages, result, {"call1": "42"})
    assert extended[1]["encrypted_content"] == "opaque"
    assert extended[-1] == {"type": "function_call_output", "call_id": "call1", "output": "42"}
    llm.chat_with_tools(extended, [TOOL])
    request = llm._client.responses.create.call_args.kwargs
    assert request["input"] == extended
    assert request["reasoning"] == {"effort": "medium"}
    assert request["max_output_tokens"] == 32768
    assert request["store"] is False
    assert request["include"] == ["reasoning.encrypted_content"]
    assert request["tools"][0]["name"] == "compute"
    assert request["tools"][0]["strict"] is False
    assert "temperature" not in request
    llm._client.chat.completions.create.assert_not_called()
    assert llm.get_usage() == {"input_tokens": 20, "output_tokens": 40}


@pytest.mark.parametrize("arguments", ['{"broken":', '"string"', '[]', 'null'])
def test_invalid_arguments_become_repair_feedback(arguments):
    llm = client()
    llm._client.responses.create.return_value = reply(arguments)
    result = llm.chat_with_tools([], [TOOL])
    assert "_parse_error" in result.tool_calls[0].arguments


def test_incomplete_warning(caplog):
    llm = client()
    llm._client.responses.create.return_value = reply(status="incomplete")
    llm.chat_with_tools([], [TOOL])
    assert "Incomplete Responses tool answer" in caplog.text


def test_text_only_response_can_be_replayed():
    llm = client()
    response = reply()
    response.output = response.output[:1]
    response.output_text = "Need more information"
    llm._client.responses.create.return_value = response
    result = llm.chat_with_tools([], [TOOL])
    assert not result.is_tool_use
    assert result.text == "Need more information"
    assert llm.extend_messages([], result, {})[0]["type"] == "reasoning"


def test_deepseek_still_uses_chat_completions():
    llm = OpenAILLM(model="deepseek-flash", api_key="test", base_url="https://api.deepseek.com")
    llm._client = Mock()
    llm._client.chat.completions.create.return_value = SimpleNamespace(
        usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content="Done", tool_calls=[]))],
    )
    assert llm.chat_with_tools([], [TOOL]).text == "Done"
    llm._client.responses.create.assert_not_called()


def test_connection_retry(monkeypatch):
    import openai
    monkeypatch.setattr("orpilot.llm.base.time.sleep", lambda seconds: None)
    llm = client()
    llm._client.responses.create.side_effect = [
        openai.APIConnectionError(request=Mock()), reply(),
    ]
    assert llm.chat_with_tools([], [TOOL]).is_tool_use
    assert llm._client.responses.create.call_count == 2
