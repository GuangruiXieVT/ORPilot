"""Direct code generation node — LLM writes solver code directly (no IR)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from orpilot.llm.base import BaseLLM
from orpilot.prompts.direct_code_gen import build_system_prompt
from orpilot.workflow.state import WorkflowState

_INSTRUCTIONS = "\nReturn the complete Python solver code as plain text (no markdown fences)."
_PREVIEW_CHARS = 1200


def _strip_fences(text: str) -> str:
    pattern = r"```(?:python)?\s*\n?(.*?)```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def _preview(text: str) -> str:
    """Return a compact response preview suitable for retry feedback."""
    cleaned = text.strip()
    if len(cleaned) <= _PREVIEW_CHARS:
        return cleaned
    return cleaned[:_PREVIEW_CHARS] + "\n...[truncated]..."


def direct_code_gen_node(state: WorkflowState, llm: BaseLLM) -> WorkflowState:
    """Call the LLM to write solver code in a single pass.

    On fresh call: sends problem + full csv_schemas upfront.
    On retry (error_context set): sends previous code + error and asks for a fix.
    """
    problem = state["problem"]
    user_data = state.get("user_data")
    solver = state.get("solver_name", "pulp")

    csv_schemas: dict[str, dict] = {}
    if user_data and user_data.csv_specs:
        raw_tables = user_data.raw_tables or {}
        for spec in user_data.csv_specs:
            stem = Path(spec.filename).stem
            rows = raw_tables.get(stem, [])
            col_names = [c.name for c in spec.columns]
            distinct: dict[str, list] = {}
            for col in col_names:
                seen: dict = {}
                for row in rows:
                    v = str(row[col]) if col in row else ""
                    seen[v] = None
                distinct[col] = list(seen.keys())[:30]
            csv_schemas[stem] = {
                "columns": {c.name: c.dtype for c in spec.columns},
                "sample": rows[0] if rows else {},
                "optional": spec.optional,
                "distinct_values": distinct,
                "row_count": len(rows),
            }

    problem_dict = json.loads(problem.model_dump_json())
    problem_dict.pop("csv_file_paths", None)

    user_payload: dict = {"problem": problem_dict}
    if csv_schemas:
        user_payload["csv_schemas"] = csv_schemas

    system_prompt = build_system_prompt(solver) + _INSTRUCTIONS
    error_context = state.get("error_context")
    existing_code = state.get("generated_code", "")

    if error_context:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload)},
        ]
        if existing_code:
            messages.append({"role": "assistant", "content": existing_code})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"The previous solver code response failed with the following error:\n\n"
                    f"{error_context}\n\n"
                    "Return a complete Python implementation containing exactly one "
                    "`def solve(data: dict[str, list[dict]], time_limit: int | None = None, "
                    "show_solver_log: bool = False) -> dict:` function. Return corrected "
                    "Python only -- no markdown fences and no explanation."
                ),
            }
        )
    else:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload)},
        ]

    response = llm.chat(messages)
    code = _strip_fences(response)
    if "def solve(" in code:
        return {
            **state,
            "generated_code": code,
            "error_context": "",
            "current_node": "direct_code_gen",
        }

    return {
        **state,
        "generated_code": "",
        "error_context": (
            "Direct code generation returned a response without the required "
            "`def solve(` function. Response preview:\n"
            f"{_preview(response)}"
        ),
        "current_node": "direct_code_gen",
        "retry_count": state.get("retry_count", 0) + 1,
    }
