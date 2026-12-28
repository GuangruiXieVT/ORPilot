"""TextIngestor — parse a plain-text OR problem into structured data via LLM."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import BaseModel

from orpilot.llm.base import BaseLLM
from orpilot.models.problem import (
    Constraint,
    ObjectiveType,
    ProblemDefinition,
    ProblemType,
)
from orpilot.prompts.ingestor import SYSTEM_PROMPT

logger = logging.getLogger(__name__)
_MAX_ATTEMPTS = 3


class _IngestedPayload(BaseModel):
    problem: dict[str, Any]
    tables: dict[str, list[dict[str, Any]]]


def _strip_fences(text: str) -> str:
    pattern = r"```(?:json)?\s*\n?(.*?)```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def _parse_problem_type(raw: str) -> ProblemType:
    mapping = {
        "transportation": ProblemType.TRANSPORTATION,
        "assignment": ProblemType.ASSIGNMENT,
        "scheduling": ProblemType.SCHEDULING,
        "network_flow": ProblemType.NETWORK_FLOW,
        "linear_programming": ProblemType.LINEAR_PROGRAMMING,
        "integer_programming": ProblemType.INTEGER_PROGRAMMING,
        "mixed_integer": ProblemType.MIXED_INTEGER,
    }
    return mapping.get(raw.lower().strip(), ProblemType.OTHER)


def _parse_objective_type(raw: str) -> ObjectiveType:
    if raw.lower().strip() == "maximize":
        return ObjectiveType.MAXIMIZE
    return ObjectiveType.MINIMIZE


class TextIngestor:
    """Parse a plain-text benchmark problem description using up to three attempts for invalid output."""

    def ingest(
        self, text: str, llm: BaseLLM
    ) -> tuple[ProblemDefinition, dict[str, list[dict[str, Any]]]]:
        """Parse *text* and return ``(problem_def, tables_dict)``.

        ``tables_dict`` maps each table stem to a list of row dicts.
        Raises ``ValueError`` if the LLM response cannot be parsed.
        """
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            response = llm.chat(messages)
            try:
                return self._parse_response(response, text)
            except (ValueError, TypeError) as exc:
                preview = response.strip()[:1200] or "[empty response]"
                detail = f"{str(exc)[:1200]}\nResponse preview:\n{preview}"
                logger.warning(
                    "[Ingestor] Invalid response (attempt %s/%s): %s",
                    attempt, _MAX_ATTEMPTS, detail,
                )
                if attempt == _MAX_ATTEMPTS:
                    raise ValueError(
                        f"TextIngestor: failed after {_MAX_ATTEMPTS} attempts: {detail}"
                    ) from exc
                messages = messages[:2] + [{
                    "role": "user",
                    "content": (
                        f"The previous extraction could not be parsed: {detail}\n"
                        "Return a complete corrected JSON object with a problem object "
                        "and tables mapping table names to lists of row objects. "
                        "Extract data from the original problem; do not solve it. "
                        "Return JSON only, with no explanation."
                    ),
                }]

    @staticmethod
    def _parse_response(
        response: str, text: str,
    ) -> tuple[ProblemDefinition, dict[str, list[dict[str, Any]]]]:
        raw = _strip_fences(response)
        if not raw:
            raise ValueError("LLM returned an empty response")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"LLM returned invalid JSON: {exc}") from exc

        payload = _IngestedPayload.model_validate(data)
        p = payload.problem
        for field in ("problem_type", "objective"):
            if field in p and not isinstance(p[field], str):
                raise ValueError(f"problem.{field} must be a string")
        if not isinstance(p.get("constraints", []), list):
            raise ValueError("problem.constraints must be a list")
        constraints = [
            Constraint(description=c) if isinstance(c, str) else Constraint(**c)
            for c in p.get("constraints", [])
        ]
        problem_def = ProblemDefinition(
            title=p.get("title", ""),
            description=p.get("description", text),
            problem_type=_parse_problem_type(p.get("problem_type", "other")),
            objective=_parse_objective_type(p.get("objective", "minimize")),
            objective_description=p.get("objective_description", ""),
            constraints=constraints,
            decision_variables=p.get("decision_variables", []),
        )
        tables = payload.tables
        return problem_def, tables
