"""Paired direct-code -> IR -> compiled-code experiments on identical inputs."""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

from orpilot.benchmark.runner import BenchmarkRunner, _write_tables_to_dir
from orpilot.workflow.nodes.ir_builder import ir_builder_on_demand_node


def _json_default(value):
    # Anthropic message histories can contain SDK Pydantic content blocks.
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def _usage(llm) -> dict:
    return dict(llm.get_usage()) if hasattr(llm, "get_usage") else {}


def _delta(before, after) -> dict:
    return {key: after.get(key, 0) - before.get(key, 0)
            for key in ("input_tokens", "output_tokens")}


def _finite(value) -> bool:
    return value is not None and math.isfinite(value)


def reproduces(reference, candidate, *, atol=1e-4, rtol=1e-4) -> bool:
    """Compare finite objectives using a tolerance fixed before the experiment."""
    return (_finite(reference) and _finite(candidate)
            and abs(reference - candidate) <= max(atol, rtol * abs(reference)))


class _RecordingLLM:
    """Delegate to the configured provider and retain only serializable messages."""
    def __init__(self, llm):
        self.llm = llm
        self.calls = []

    def __getattr__(self, name):
        return getattr(self.llm, name)

    def chat(self, messages, **kwargs):
        self.calls.append({"method": "chat", "messages": copy.deepcopy(messages)})
        return self.llm.chat(messages, **kwargs)

    def chat_with_tools(self, messages, tools, **kwargs):
        self.calls.append({"method": "chat_with_tools", "messages": copy.deepcopy(messages)})
        response = self.llm.chat_with_tools(messages, tools, **kwargs)
        self.calls[-1]["tool_calls"] = [
            {"name": call.name, "arguments": call.arguments}
            for call in response.tool_calls
        ]
        return response

    @property
    def rag_effective(self):
        return any("## Retrieved IR Pattern References" in str(message.get("content", ""))
                   for call in self.calls if call["method"] == "chat_with_tools"
                   for message in call["messages"] if message.get("role") == "user")


def compare_ir_rag(case, llm, *, runner=None, solver="pulp", output_dir=None,
                   embed_api_key=None, embed_model=None, rag_first=False,
                   atol=1e-4, rtol=1e-4) -> dict:
    """Solve once, then independently generate and re-solve IR with RAG off/on.

    Schema-validation tool retries are identical in both arms. No solution
    validator or compiler/solver feedback is supplied to either IR generator.
    Failed direct solves remain in the report, outside the paired denominator.
    """
    if atol < 0 or rtol < 0 or not math.isfinite(atol + rtol):
        raise ValueError("Objective tolerances must be finite and nonnegative")
    runner = runner or BenchmarkRunner(timeout=180)
    case_dir = Path(output_dir) / case.name if output_dir is not None else None
    order = ["with_rag", "without_rag"] if rag_first else ["without_rag", "with_rag"]
    report = {"case_name": case.name, "expected_objective": case.expected_objective,
              "benchmark_tolerance": case.objective_tolerance,
              "reproduction_atol": atol, "reproduction_rtol": rtol,
              "order": order, "eligible": False, "direct": {}, "variants": {}}
    if hasattr(llm, "reset_usage"):
        llm.reset_usage()
    initial_usage = _usage(llm)
    baseline_usage = None
    callback_time = 0.0

    def after_solve(state):
        nonlocal callback_time, baseline_usage
        callback_start = time.monotonic()
        baseline_usage = _delta(initial_usage, _usage(llm))
        frozen = copy.deepcopy(state)
        reference = frozen["solution"].objective_value
        if not _finite(reference):
            return
        report["eligible"] = True
        tables = copy.deepcopy(frozen["user_data"].raw_tables)
        if case_dir:
            direct_dir = case_dir / "direct"
            direct_dir.mkdir(parents=True, exist_ok=True)
            (direct_dir / "model.py").write_text(frozen["generated_code"], encoding="utf-8")
            write_json(direct_dir / "data.json", tables)
            csv_dir = direct_dir / "csv"
            csv_dir.mkdir(exist_ok=True)
            # Do not allow generated table names to escape the artifact directory.
            if any(Path(name).name != name or "\\" in name or name in (".", "..")
                   for name in tables):
                raise ValueError("Unsafe table name in benchmark data")
            _write_tables_to_dir(tables, csv_dir)
            problem = frozen["problem"].model_dump(mode="json")
            problem["csv_file_paths"] = {name: str((csv_dir / f"{name}.csv").resolve())
                                         for name in tables if tables[name]}
            write_json(direct_dir / "session.json", {
                "problem": problem, "data_dir": str(csv_dir.resolve()),
                "csv_specs": [spec.model_dump(mode="json")
                              for spec in frozen["user_data"].csv_specs],
                "solver": solver,
            })

        for condition in order:
            enabled = condition == "with_rag"
            recording = _RecordingLLM(llm)
            before = _usage(llm)
            started = time.monotonic()
            metrics = {"ir_generated": False, "compiled": False, "replicated": False,
                       "benchmark_passed": False, "rag_enabled": enabled,
                       "rag_effective": False, "solver_status": None,
                       "objective_value": None, "error": None,
                       "compile_solve_latency_s": 0.0}
            variant_dir = case_dir / condition if case_dir else None
            try:
                variant_state = {**copy.deepcopy(frozen), "ir_model": None,
                                 "error_context": "", "retry_count": 0,
                                 "rag_enabled": enabled, "embed_api_key": embed_api_key,
                                 "embed_model": embed_model}
                generated = ir_builder_on_demand_node(variant_state, recording)
                metrics["generation_latency_s"] = time.monotonic() - started
                metrics["rag_effective"] = recording.rag_effective
                ir = generated.get("ir_model")
                if ir is None:
                    raise ValueError("IR generation returned no accepted IR")
                metrics["ir_generated"] = True
                if variant_dir:
                    write_json(variant_dir / "ir.json", ir)
                result = runner.run_compiler_only(case, ir, copy.deepcopy(tables), solver=solver)
                metrics.update(compiled=bool(result.generated_code), solver_status=result.status,
                               objective_value=result.objective_value if _finite(result.objective_value) else None,
                               compile_solve_latency_s=result.solve_time or 0.0,
                               benchmark_passed=result.status in ("optimal", "feasible") and result.passed,
                               error=result.error)
                metrics["replicated"] = (
                    not result.error and result.status in ("optimal", "feasible")
                    and reproduces(reference, result.objective_value, atol=atol, rtol=rtol)
                )
                if enabled and not recording.rag_effective:
                    metrics.update(replicated=False, error="RAG requested but no reference context was supplied")
                if variant_dir:
                    if result.generated_code:
                        (variant_dir / "model.py").write_text(result.generated_code, encoding="utf-8")
                    if result.lp_content:
                        (variant_dir / "model.lp").write_text(result.lp_content, encoding="utf-8")
            except Exception as exc:
                metrics["error"] = str(exc)
            finally:
                metrics.setdefault("generation_latency_s", time.monotonic() - started)
                metrics["rag_effective"] = recording.rag_effective
                metrics.update(_delta(before, _usage(llm)))
                report["variants"][condition] = metrics
                if variant_dir:
                    write_json(variant_dir / "trace.json", recording.calls)
                    write_json(variant_dir / "result.json", metrics)
        callback_time = time.monotonic() - callback_start

    direct = runner.run_direct_pipeline(case, llm, solver=solver, generate_ir=False,
                                        after_direct_solve=after_solve)
    report["direct"] = {
        "status": direct.status, "objective_value": direct.objective_value if _finite(direct.objective_value) else None,
        "benchmark_passed": direct.status in ("optimal", "feasible") and direct.passed,
        "error": direct.error, "latency_s": max(0.0, (direct.solve_time or 0.0) - callback_time),
        **(baseline_usage if baseline_usage is not None else _delta(initial_usage, _usage(llm))),
    }
    if case_dir:
        write_json(case_dir / "result.json", report)
        if direct.lp_content:
            direct_dir = case_dir / "direct"
            direct_dir.mkdir(exist_ok=True)
            (direct_dir / "model.lp").write_text(direct.lp_content, encoding="utf-8")
    return report


def summarize_ir_rag(reports: list[dict]) -> dict:
    eligible = [r for r in reports if r["eligible"]]
    correct = [r for r in eligible if r["direct"]["benchmark_passed"]]
    summary = {"total_cases": len(reports), "eligible_cases": len(eligible),
               "direct_failures": len(reports) - len(eligible),
               "direct_benchmark_passed": len(correct), "variants": {}}
    for condition in ("without_rag", "with_rag"):
        variants = [r["variants"][condition] for r in eligible]
        reproduced = sum(v["replicated"] for v in variants)
        summary["variants"][condition] = {
            "ir_generated": sum(v["ir_generated"] for v in variants),
            "compiled": sum(v["compiled"] for v in variants),
            "replicated": reproduced, "failed": len(eligible) - reproduced,
            "reproduction_rate": reproduced / len(eligible) if eligible else None,
            "benchmark_passed": sum(v["benchmark_passed"] for v in variants),
            "replicated_from_correct_direct": sum(r["variants"][condition]["replicated"] for r in correct),
            "input_tokens": sum(v.get("input_tokens", 0) for v in variants),
            "output_tokens": sum(v.get("output_tokens", 0) for v in variants),
            "generation_latency_s": sum(v["generation_latency_s"] for v in variants),
        }
    return summary
