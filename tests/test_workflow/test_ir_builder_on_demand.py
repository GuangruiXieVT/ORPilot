"""Tests for on-demand IR builder prompt construction."""

from __future__ import annotations

from orpilot.workflow.nodes.ir_builder import _build_on_demand_user_content


def test_on_demand_prompt_includes_rag_as_secondary_reference():
    content = _build_on_demand_user_content(
        user_payload={
            "problem": {"title": "Facility Location"},
            "csv_schemas": {"sets": {"columns": {"set_name": "str"}}},
        },
        generated_code="def solve(data):\n    return {'status': 'optimal'}",
        rag_block="### Reference 1: facility_location\nIR pattern...",
    )

    assert "## On-Demand IR Generation From Working Solver Code" in content
    assert "## Retrieved IR Pattern References" in content
    assert "secondary references for IR idioms only" in content
    assert "working code" in content
    assert "authoritative" in content
    assert "facility_location" in content
    assert "def solve(data):" in content
    assert "Do not copy constraints, variables, or assumptions" in content


def test_on_demand_prompt_omits_rag_section_when_empty():
    content = _build_on_demand_user_content(
        user_payload={"problem": {"title": "Knapsack"}},
        generated_code="def solve(data):\n    return {'status': 'optimal'}",
        rag_block="",
    )

    assert "## Retrieved IR Pattern References" not in content
    assert "## Working Python Solver Code" in content
    assert "solver-agnostic ORPilot IR" in content


def test_on_demand_rag_can_be_disabled(monkeypatch):
    from orpilot.models.problem import ProblemDefinition
    from orpilot.workflow.nodes import ir_builder

    def unexpected(*args, **kwargs):
        raise AssertionError("Disabled RAG must not retrieve or classify patterns")

    captured = []
    monkeypatch.setattr(ir_builder, "_build_rag_context", unexpected)
    monkeypatch.setattr(ir_builder, "_run_tool_loop",
                        lambda llm, messages, schemas: (captured.append(messages) or {}, None, None))
    state = {"problem": ProblemDefinition(description="toy"), "rag_enabled": False,
             "generated_code": "def solve(data): pass"}
    ir_builder.ir_builder_on_demand_node(state, object())
    assert "## Retrieved IR Pattern References" not in captured[0][1]["content"]


def test_on_demand_rag_remains_enabled_by_default(monkeypatch):
    from orpilot.models.problem import ProblemDefinition
    from orpilot.workflow.nodes import ir_builder

    calls = []
    monkeypatch.setattr(ir_builder, "_build_rag_context",
                        lambda *args, **kwargs: calls.append(True) or "a retrieved reference")
    monkeypatch.setattr(ir_builder, "_run_tool_loop", lambda *args: ({}, None, None))
    ir_builder.ir_builder_on_demand_node({"problem": ProblemDefinition(description="toy")}, object())
    assert calls == [True]
