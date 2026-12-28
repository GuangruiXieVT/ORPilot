"""Offline checks for the paired IR experiment; no provider or dataset access."""
import json
from pathlib import Path

import pytest

from orpilot.benchmark import ir_comparison as comparison
from orpilot.benchmark import runner as runner_module
from orpilot.benchmark.case import BenchmarkCase
from orpilot.llm.base import ChatResponse
from orpilot.models.problem import ProblemDefinition
from orpilot.workflow.nodes import ir_builder


class FakeLLM:
    def __init__(self):
        self.reset_usage()

    def reset_usage(self):
        self.tokens = 0

    def get_usage(self):
        return {"input_tokens": self.tokens, "output_tokens": self.tokens}

    def chat_with_tools(self, messages, tools):
        self.tokens += 10
        return ChatResponse(text=None)


def scalar_ir(lower_bound=2):
    return {
        "problem_class": "Test", "model_type": "Linear Program", "sense": "minimize",
        "sets": {}, "parameters": {},
        "variables": {"x": {"description": "scalar", "domain": [], "type": "continuous",
                             "lower_bound": lower_bound, "upper_bound": 10,
                             "upper_bound_set": None, "exclude_diagonal": False}},
        "objective": {"sense": "minimize", "expression": {"type": "variable", "name": "x", "indices": []}},
        "constraints": {},
    }


@pytest.mark.parametrize("failure", [None, "mismatch", "missing_ir", "compile_error", "missing_context"])
def test_paired_experiment_uses_same_working_code_and_derived_tables(monkeypatch, tmp_path, failure):
    llm = FakeLLM()
    calls = []
    retrievals = []
    generated_states = []

    def ingest(self, text, model):
        model.tokens += 3
        return ProblemDefinition(description=text), {"input": [{"value": 1}]}

    def parameters(state, model):
        state["user_data"].raw_tables["derived"] = [{"value": 2}]
        return state

    def direct(state, model):
        calls.append("direct")
        model.tokens += 4
        return {**state, "generated_code": (
            "def solve(data, **kwargs):\n"
            "    return {'status': 'optimal', 'objective_value': data['derived'][0]['value']}\n"
        )}

    def context_with_usage(problem, **kwargs):
        retrievals.append(problem.description)
        assert all(Path(p).exists() for p in problem.csv_file_paths.values())
        llm.tokens += 5
        return "" if failure == "missing_context" else "## Retrieved Reference Examples\n### Reference 1: toy"

    def tool_loop(model, messages, schemas):
        model.chat_with_tools(messages, [])
        has_rag = "## Retrieved IR Pattern References" in messages[1]["content"]
        if has_rag and failure == "missing_ir":
            return None, None, "No valid IR"
        if has_rag and failure == "compile_error":
            return {"invalid": True}, None, None
        return scalar_ir(3 if has_rag and failure == "mismatch" else 2), None, None

    actual_builder = ir_builder.ir_builder_on_demand_node

    def observe(state, model):
        generated_states.append((state["rag_enabled"], state["generated_code"],
                                 state["user_data"].raw_tables["derived"][0]["value"]))
        result = actual_builder(state, model)
        state["user_data"].raw_tables["derived"][0]["value"] = 999
        return result

    monkeypatch.setattr(runner_module.TextIngestor, "ingest", ingest)
    monkeypatch.setattr(runner_module, "param_computation_node", parameters)
    monkeypatch.setattr(runner_module, "direct_code_gen_node", direct)
    monkeypatch.setattr(ir_builder, "_build_rag_context", context_with_usage)
    monkeypatch.setattr(ir_builder, "_run_tool_loop", tool_loop)
    monkeypatch.setattr(comparison, "ir_builder_on_demand_node", observe)
    case = BenchmarkCase("toy", "Minimize x >= 2", expected_objective=2)
    report = comparison.compare_ir_rag(case, llm, output_dir=tmp_path, rag_first=True)
    assert calls == ["direct"]
    assert len(retrievals) == 1
    assert [s[0] for s in generated_states] == [True, False]
    assert generated_states[0][1:] == generated_states[1][1:]
    assert generated_states[0][2] == 2
    assert report["eligible"]
    assert report["direct"]["input_tokens"] == 7
    assert report["variants"]["without_rag"]["replicated"]
    with_rag = report["variants"]["with_rag"]
    assert with_rag["replicated"] == (failure is None)
    assert with_rag["input_tokens"] == 15
    assert report["variants"]["without_rag"]["input_tokens"] == 10
    assert json.loads((tmp_path / "toy/direct/data.json").read_text())["derived"] == [{"value": 2}]
    session = json.loads((tmp_path / "toy/direct/session.json").read_text())
    assert all(Path(p).exists() for p in session["problem"]["csv_file_paths"].values())
    assert (tmp_path / "toy/without_rag/model.py").exists()
    assert json.loads((tmp_path / "toy/result.json").read_text()) == report
    summary = comparison.summarize_ir_rag([report])
    assert summary["eligible_cases"] == 1
    assert summary["variants"]["with_rag"]["failed"] == int(failure is not None)


def test_direct_failure_stays_in_denominator_without_ir_calls(monkeypatch, tmp_path):
    def fail_ingest(*args):
        raise ValueError("cannot ingest")

    monkeypatch.setattr(runner_module.TextIngestor, "ingest", fail_ingest)
    monkeypatch.setattr(comparison, "ir_builder_on_demand_node",
                        lambda *args: pytest.fail("IR should not run after ingestion failure"))
    report = comparison.compare_ir_rag(BenchmarkCase("bad", "text"), FakeLLM(), output_dir=tmp_path)
    assert not report["eligible"]
    assert report["variants"] == {}
    summary = comparison.summarize_ir_rag([report])
    assert summary["total_cases"] == summary["direct_failures"] == 1
    assert summary["variants"]["with_rag"]["reproduction_rate"] is None


@pytest.mark.parametrize("reference,candidate,expected", [
    (0, 0.00001, True), (0, 0.001, False), (1000000, 1000001, True),
    (-2, -2.1, False), (None, 1, False), (1, float("nan"), False),
    (float("inf"), float("inf"), False),
])
def test_reproduction_requires_finite_objectives(reference, candidate, expected):
    assert comparison.reproduces(reference, candidate) == expected



def test_artifact_json_supports_provider_content_blocks(tmp_path):
    from pydantic import BaseModel

    class ContentBlock(BaseModel):
        type: str = "text"
        text: str = "schema validation feedback"

    comparison.write_json(tmp_path / "trace.json", [{"content": [ContentBlock()]}])
    assert json.loads((tmp_path / "trace.json").read_text())[0]["content"][0]["type"] == "text"
