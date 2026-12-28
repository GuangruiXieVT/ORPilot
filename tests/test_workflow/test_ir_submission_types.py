"""Malformed IR tool payloads must produce feedback instead of crashing."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from orpilot.workflow.nodes.ir_builder import _exec_submit_ir, _run_tool_loop


@pytest.mark.parametrize("payload", ['{"variables": {}}', "_parse_error", [], None, 123])
def test_non_object_ir_is_rejected(payload):
    error = _exec_submit_ir(payload)
    assert "ir must be a JSON object" in error


def test_string_ir_is_returned_to_llm_for_correction(monkeypatch):
    corrected = {"variables": {"x": {}}, "constraints": {"limit": {}}}
    real_validate = _exec_submit_ir
    monkeypatch.setattr(
        "orpilot.workflow.nodes.ir_builder._exec_submit_ir",
        lambda ir: None if ir is corrected else real_validate(ir),
    )
    monkeypatch.setattr(
        "orpilot.workflow.nodes.ir_builder._check_hardcoded_indices", lambda *args: [],
    )
    llm = Mock()
    llm.chat_with_tools.side_effect = [
        SimpleNamespace(is_tool_use=True, tool_calls=[
            SimpleNamespace(name="submit_ir", id="first", arguments={"ir": '{"variables": {}}'}),
        ]),
        SimpleNamespace(is_tool_use=True, tool_calls=[
            SimpleNamespace(name="submit_ir", id="second", arguments={"ir": corrected}),
        ]),
    ]
    llm.extend_messages.side_effect = lambda messages, response, results: messages + [
        {"role": "tool", "content": results["first"]},
    ]
    result, unsupported, failure = _run_tool_loop(llm, [], {})
    assert result is corrected
    assert unsupported is None and failure is None
    assert llm.chat_with_tools.call_count == 2
    assert "JSON object" in llm.chat_with_tools.call_args.args[0][-1]["content"]
