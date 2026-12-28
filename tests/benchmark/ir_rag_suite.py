"""Shared pytest runner for paired IR reproduction benchmarks."""

import datetime
import hashlib
import json

from orpilot.benchmark.ir_comparison import compare_ir_rag, summarize_ir_rag, write_json
from orpilot.benchmark.runner import BenchmarkRunner
from orpilot.rag import INDEX_PATH, load_index, reset_retriever_cache


def run_ir_rag_suite(
    cases, llm_fixture, *, dataset, save_dir, solver, embed_api_key,
    embed_model, temperature, difficulty=None,
):
    """Run both conditions and save results before asserting reproduction failures."""
    assert cases, f"No cases selected from {dataset}"
    index = load_index()
    assert index and index.get("examples"), (
        "A nonempty RAG index is required. Build it with `orpilot rag build` before this test."
    )
    reset_retriever_cache()
    metadata = {
        "run_id": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset": dataset,
        "solver": solver, "temperature": temperature,
        "llm_provider_class": type(llm_fixture).__name__,
        "llm_model": getattr(llm_fixture, "_model", None),
        "effective_temperature": getattr(llm_fixture, "_temperature", None),
        "index_sha256": hashlib.sha256(INDEX_PATH.read_bytes()).hexdigest(),
        "index_examples": len(index["examples"]),
        "index_embedding_model": index.get("embedding_model"),
        "configured_embedding_model": embed_model,
        "embedding_key_available": bool(embed_api_key),
        "index_has_embeddings": all(e.get("embedding") for e in index["examples"]),
        "reproduction_atol": 1e-4, "reproduction_rtol": 1e-4,
    }
    if difficulty is not None:
        metadata["difficulty"] = difficulty
    runner = BenchmarkRunner(timeout=180)
    reports = []
    failures = []
    for i, case in enumerate(cases):
        report = compare_ir_rag(
            case, llm_fixture, runner=runner, solver=solver, output_dir=save_dir,
            embed_api_key=embed_api_key, embed_model=embed_model,
            rag_first=bool(i % 2),
        )
        reports.append(report)
        if not report["eligible"]:
            failures.append(f"{case.name}: direct solve failed: {report['direct']['error']}")
        for condition, result in report["variants"].items():
            if not result["replicated"]:
                failures.append(f"{case.name}/{condition}: {result['error'] or 'objective mismatch'}")
        summary = summarize_ir_rag(reports)
        if save_dir:
            write_json(save_dir / "metrics_ir_rag_comparison.json", {
                **metadata, "completed_cases": len(reports), "selected_cases": len(cases),
                "summary": summary, "cases": reports,
            })
        outcomes = ", ".join(
            f"{condition}={'PASS' if result['replicated'] else 'FAIL'}"
            for condition, result in report["variants"].items()
        ) or "direct solve failed"
        print(f"[{i + 1}/{len(cases)}] {case.name}: {outcomes}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    assert not failures, "IR reproduction failures:\n" + "\n".join(failures)
