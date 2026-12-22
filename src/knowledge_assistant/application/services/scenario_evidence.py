"""Hydrate human-readable steps from the cited snapshot without parsing model text."""

import re
from collections.abc import Iterator

from knowledge_assistant.domain.models import Document

from ..contracts import ScenarioStep, StepRow

_KEYWORDS = {"Context": "Given", "Action": "When", "Outcome": "Then"}
_PREFIX = re.compile(r"^(Given|When|Then|And|But)\s+(.+)$", re.I | re.S)


def duration_ms(record: dict) -> int | None:
    start, stop = record.get("start"), record.get("stop")
    if type(start) is int and type(stop) is int and 0 <= start <= stop:
        return stop - start
    return None


def _gherkin(steps: list) -> Iterator[ScenarioStep]:
    for step in steps:
        if not isinstance(step, dict) or not isinstance(step.get("text"), str):
            continue
        argument = step.get("argument") or {}
        rows = (argument.get("dataTable") or {}).get("rows", [])
        yield ScenarioStep(
            text=step["text"],
            keyword=_KEYWORDS.get(step.get("type")),
            rows=[StepRow(cells=[c["value"] for c in row["cells"]]) for row in rows],
            doc_string=(argument.get("docString") or {}).get("content"),
        )


def _allure(steps: list) -> Iterator[ScenarioStep]:
    pending = [(step, 0) for step in reversed(steps)]
    while pending:
        step, depth = pending.pop()
        if not isinstance(step, dict):
            continue
        name = step.get("name")
        if isinstance(name, str) and name.strip():
            match = _PREFIX.match(name.strip())
            status = step.get("status")
            yield ScenarioStep(
                keyword=match[1].title() if match else None,
                text=match[2] if match else name,
                depth=depth,
                status=status if isinstance(status, str) else None,
                duration_ms=duration_ms(step),
            )
        children = step.get("steps")
        if isinstance(children, list):
            pending.extend((child, depth + 1) for child in reversed(children))


def scenario_steps(doc: Document) -> list[ScenarioStep]:
    steps = doc.payload.get("steps")
    if not isinstance(steps, list):
        return []
    return list(_allure(steps) if doc.kind == "execution" else _gherkin(steps))
