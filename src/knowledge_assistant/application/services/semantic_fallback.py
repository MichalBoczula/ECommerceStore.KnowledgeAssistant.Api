"""Bounded interpretation of unresolved wording. Only local documents can become hints."""

import logging
import re
from dataclasses import dataclass, replace
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from knowledge_assistant.domain.models import Document
from knowledge_assistant.domain.semantic.operations import OperationMap
from knowledge_assistant.domain.text import tokens

from .answer_mapping import AnswerMapping, Profile
from .evidence_catalog import lookup_contracts
from .evidence_projection import encoded
from .query_planning import named_services
from .structured_query import QueryPlan

MAX_CANDIDATES = 8
MAX_BYTES = 4096
logger = logging.getLogger(__name__)


class Interpretation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["select", "clarify", "abstain"]
    labels: list[str] = Field(max_length=MAX_CANDIDATES)
    intent: Literal[
        "contract",
        "request",
        "response",
        "validation",
        "flow",
        "errors",
        "scenarios",
        "executions",
        "dependencies",
    ]
    profile: Profile


@runtime_checkable
class Interpreter(Protocol):
    @property
    def interpreter_enabled(self) -> bool: ...

    def interpret(self, body: dict) -> Interpretation | None: ...


@dataclass(frozen=True)
class Resolution:
    plan: QueryPlan
    mapping: AnswerMapping
    hints: tuple[Document, ...] = ()


def _shortlist(plan: QueryPlan, operations: OperationMap, docs: list[Document]) -> list[Document]:
    text = plan.query.question
    if (
        len(text) > 800
        or "/" in text
        or plan.questions
        or plan.candidates
        or re.search(r"\b(?:endpoints|endpoint matrix)\b", text, re.I)
        or (
            plan.entities
            and plan.intents.intersection(
                {"validation", "scenarios", "executions", "errors", "flow", "dependencies"}
            )
        )
    ):
        return []
    services = named_services(text) | {service for service, _ in plan.entities}
    if not services <= set(plan.services):
        return []
    scoped = [
        d
        for d in docs
        if d.kind == "api_contract"
        and d.source.service in plan.services
        and d.source.snapshot_id == plan.query.snapshot_id
    ]
    if lookup_contracts(text, scoped) or any(
        d.operation_id and d.operation_id.casefold() in text.casefold() for d in scoped
    ):
        return []
    aliases = operations.matching_entities(plan.entities)
    terms = tokens(text) - {"get", "create", "add", "update", "delete", "api", "id", "post", "new"}
    groups = {}
    action_services = {d.source.service for d in scoped if aliases.get(d.id) in plan.actions}
    for d in scoped:
        if services and d.source.service not in services:
            continue
        if d.source.service in action_services and aliases.get(d.id) not in plan.actions:
            continue
        overlap = terms & tokens(f"{d.operation_id or ''} {d.payload['path']}")
        score = (3 if d.id in aliases else 0) + len(overlap)
        if score:
            groups.setdefault(d.source.service, []).append((-score, d.id, d))
    if not groups or not services <= groups.keys():
        return []
    # Round robin so a large Products catalog cannot crowd out another service.
    ranked = [sorted(groups[s], key=lambda row: row[:2]) for s in sorted(groups)]
    return [rows[i][2] for i in range(MAX_CANDIDATES) for rows in ranked if i < len(rows)][
        :MAX_CANDIDATES
    ]


def resolve_semantics(
    plan: QueryPlan,
    mapping: AnswerMapping,
    operations: OperationMap,
    docs: list[Document],
    interpreter: Interpreter,
) -> Resolution:
    original = Resolution(plan, mapping)
    replay = bool(plan.query.operation_source_id)
    if plan.route not in ("scoped", "cross_service") and not (
        replay and plan.route == "clarify" and not plan.candidates
    ):
        return original
    if replay:
        plan = replace(plan, services=tuple(sorted({d.source.service for d in docs})))
    choices = _shortlist(plan, operations, docs)
    if not choices or len({d.source.id for d in choices}) != len(choices):
        return original
    labels = {f"O{i}": d for i, d in enumerate(choices, 1)}
    body = {
        "question": plan.query.question,
        "sections": list(plan.sections),
        "operations": [
            {
                "label": key,
                "service": d.source.service,
                "method": d.payload["method"],
                "path": d.payload["path"],
                "operationId": d.operation_id,
            }
            for key, d in labels.items()
        ],
    }
    if len(encoded(body)) > MAX_BYTES:
        return original
    if replay:
        # choose_operation checks membership and rejects invalid or singleton selections.
        return Resolution(replace(plan, candidates=tuple(choices)), mapping)
    result = interpreter.interpret(body)
    if not result or result.decision == "abstain":
        return original
    keys = set(result.labels)
    if not keys or len(keys) != len(result.labels) or not keys <= labels.keys():
        return original
    selected = tuple(labels[k] for k in result.labels)
    services = tuple(dict.fromkeys(d.source.service for d in selected))
    if result.decision == "clarify":
        if plan.query.service != "all" or len(selected) < 2 or keys != labels.keys():
            return original
        return Resolution(replace(plan, route="clarify", candidates=selected), mapping)
    required = named_services(plan.query.question) | {s for s, _ in plan.entities}
    if not required <= set(services) or (
        len(services) > 1 and not mapping.cross_service and len(required) < 2
    ):
        return original
    expected = {
        "validation": Profile.VALIDATION,
        "errors": Profile.FAILURE,
        "scenarios": Profile.TESTS,
        "executions": Profile.TESTS,
        "flow": Profile.FLOW,
        "dependencies": Profile.CROSS_SERVICE,
    }
    if result.profile != expected.get(result.intent, Profile.OPERATION) and not (
        len(services) > 1 and result.profile == Profile.CROSS_SERVICE
    ):
        return original
    if (
        mapping.profile in (Profile.FAILURE, Profile.TESTS, Profile.VALIDATION)
        and result.profile != mapping.profile
    ):
        return original
    if plan.sections and result.intent not in plan.sections:
        return original
    sections = plan.sections or (result.intent,)
    updated = replace(
        plan,
        services=services,
        required=frozenset(services),
        sections=sections,
        intents=plan.intents | {result.intent},
        candidates=selected,
    )
    logger.info("knowledge_interpretation selected=%d services=%d", len(selected), len(services))
    return Resolution(updated, AnswerMapping(result.profile, sections, len(services) > 1), selected)
