from __future__ import annotations

import pytest

from orpilot.llm.base import BaseLLM, ChatResponse, ToolDefinition
from orpilot.models.problem import ProblemDefinition
from orpilot.models.data import UserData
from orpilot.workflow.edges import after_direct_code_gen
from orpilot.workflow.nodes.direct_code_gen import direct_code_gen_node


class SequencedLLM(BaseLLM):
    def __init__(self, responses: list[str]) -> None:
        super().__init__()
        self.responses = responses
        self.messages: list[list[dict]] = []

    def chat(self, messages: list[dict]) -> str:
        self.messages.append(messages)
        if not self.responses:
            raise AssertionError("No fake LLM responses left")
        return self.responses.pop(0)

    def structured_output(self, messages: list[dict], schema):
        raise NotImplementedError

    def chat_with_tools(self, messages: list[dict], tools: list[ToolDefinition]) -> ChatResponse:
        raise NotImplementedError

    def extend_messages(
        self,
        messages: list[dict],
        response: ChatResponse,
        results: dict[str, str],
    ) -> list[dict]:
        raise NotImplementedError


def _state() -> dict:
    return {
        "problem": ProblemDefinition(description="Minimize cost."),
        "user_data": UserData(raw_tables={}, csv_specs=[]),
        "generated_code": "",
        "error_context": "",
        "current_node": "direct_code_gen",
        "solver_name": "pulp",
        "retry_count": 0,
        "max_retries": 2,
    }


def test_direct_code_gen_retries_when_response_has_no_solve_function() -> None:
    llm = SequencedLLM([
        "I cannot solve this without more context.",
        "def solve(data: dict[str, list[dict]], time_limit: int | None = None, show_solver_log: bool = False) -> dict:\n"
        "    return {'status': 'optimal', 'objective_value': 0.0, 'variables': {}, 'variable_groups': []}\n",
    ])

    first = direct_code_gen_node(_state(), llm)

    assert first["generated_code"] == ""
    assert "without the required `def solve(` function" in first["error_context"]
    assert first["retry_count"] == 1
    assert after_direct_code_gen(first) == "direct_code_gen"

    second = direct_code_gen_node(first, llm)

    assert second["error_context"] == ""
    assert "def solve(" in second["generated_code"]
    assert after_direct_code_gen(second) == "solver_runner"
    assert "previous solver code response failed" in llm.messages[1][-1]["content"]


def test_direct_code_gen_exhausted_malformed_response_routes_to_reporter() -> None:
    state = {
        **_state(),
        "error_context": "Direct code generation returned prose.",
        "retry_count": 2,
        "max_retries": 2,
    }

    assert after_direct_code_gen(state) == "reporter"
