"""One internal routing decision for the normalized, conversation-resolved query."""

import re
from dataclasses import dataclass
from typing import Literal

from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.models import Corpus, Document
from knowledge_assistant.domain.semantic import dictionary
from knowledge_assistant.domain.semantic.operations import Key, OperationMap

from ..contracts import Query, ServiceQuestion
from ..errors import ResourceNotFoundError
from .conversation import FollowUp
from .dependency_answers import dependency_question
from .evidence_catalog import exact_route, lookup_contracts, operation_key
from .query_planning import (
    SERVICE_NAMES,
    checkout_flow,
    decompose,
    investigation_questions,
    named_services,
    operation_candidates,
    synthesis_requested,
)

Route = Literal[
    "exact", "operation", "clarify", "dependencies", "investigate", "cross_service", "scoped"
]
_BROAD = re.compile(
    r"\b(?:all|every|other|remaining|any|each)\s+(?:(?:other|the|relevant)\s+)*"
    r"(?:micro)?(?:services?|contexts?|domains?|systems?|projects?)\b"
    r"|\b(?:end[ -]to[ -]end|whole (?:system|flow)|entire (?:system|flow)|system[ -]wide|e2e)\b"
    r"|\b(?:wszystk|każd|kazd|pozostał|pozostal|inn)\w*\s+"
    r"(?:mikro)?(?:usług|uslug|serwis|kontekst|projekt|system|domen)\w*"
    r"|\b(?:cał|cal)\w*\s+(?:system|proces|przepływ|przeplyw)\w*",
    re.I,
)
_CONTRACT = {"request", "response", "contract", "validation"}
ANSWER_SECTIONS = _CONTRACT | {"flow", "dependencies", "errors", "scenarios", "executions"}


@dataclass(frozen=True)
class QueryPlan:
    query: Query
    route: Route
    services: tuple[str, ...]
    required: frozenset[str]
    actions: frozenset[str]
    entities: frozenset[tuple[str, str]]
    intents: frozenset[str]
    sections: tuple[str, ...]
    candidates: tuple[Document, ...] = ()
    questions: tuple[ServiceQuestion, ...] = ()
    synthesize: bool = False

    @property
    def candidate_source_ids(self) -> tuple[str, ...]:
        return tuple(doc.source.id for doc in self.candidates)

    @property
    def ambiguous(self) -> bool:
        return len(self.candidates) > 1 and not self.query.operation_source_id


def _command(text: str) -> Key | None:
    # Only strip a suffix consisting entirely of supported section names.
    command, sep, suffix = text.rstrip("?.! ").partition(",")
    if sep:
        labels = [part.strip() for part in re.split(r"[,()]", suffix) if part.strip()]
        if not labels:
            return None
        for label in labels:
            topics = dictionary.lookup("intent", label)
            if len(topics) != 1 or next(iter(topics)).name not in _CONTRACT:
                return None
    return operation_key(command)


def build_query_plan(
    query: Query, corpus: Corpus, operations: OperationMap, follow: FollowUp | None = None
) -> QueryPlan:
    text = query.question
    all_services = query.service == "all"
    available = {d.source.service for d in corpus.documents}
    if not all_services and (query.service not in available or query.operation_source_id):
        raise ResourceNotFoundError()
    if (
        query.snapshot_id != corpus.snapshot_id
        or operations.snapshot_id != query.snapshot_id
        or (
            all_services
            and any(d.source.snapshot_id != query.snapshot_id for d in corpus.documents)
        )
    ):
        raise EvidenceVerificationError("Corpus contains mixed snapshots")

    def concepts(kind):
        return [c for group in dictionary.scan(kind, text) for c in group]

    actions = frozenset(c.name for c in concepts("action"))
    entities = frozenset((c.service, c.name) for c in concepts("entity"))
    topics = tuple(dict.fromkeys(c.name for c in concepts("intent")))
    sections = tuple(t for t in topics if t in ANSWER_SECTIONS)
    named = named_services(text) if all_services else {query.service}
    services = tuple(
        s for s in SERVICE_NAMES if s in available and (all_services or s == query.service)
    )
    candidates = ()

    def finish(route: Route, questions=(), synthesize=False):
        selected = services
        required = named or set(services)
        if route in ("exact", "operation", "clarify"):
            selected = tuple(dict.fromkeys(d.source.service for d in candidates))
            required = set(selected)
        elif questions:
            required = {q.service for q in questions}
            selected = tuple(s for s in services if s in required)
        elif (
            route == "cross_service" and not follow and len(named) >= 2 and not _BROAD.search(text)
        ):
            # Undecomposed comparisons can otherwise invoke every service in the snapshot.
            # Keep implicit entities too (e.g. a phone in a Users/Orders question).
            relevant = named | {service for service, _ in entities}
            if named <= available:
                selected = tuple(s for s in services if s in relevant)
        return QueryPlan(
            query=query,
            route=route,
            services=selected,
            required=frozenset(required),
            actions=actions,
            entities=entities,
            intents=frozenset(topics),
            sections=sections,
            candidates=candidates,
            questions=tuple(questions),
            synthesize=synthesize,
        )

    if exact_route(text):
        candidates = tuple(
            lookup_contracts(
                text,
                [
                    d
                    for d in corpus.documents
                    if d.source.service in services and d.source.snapshot_id == query.snapshot_id
                ],
            )
        )
        if len({d.source.service for d in candidates}) != len(candidates):
            raise EvidenceVerificationError("Ambiguous operation in a single service")
        return finish("exact")
    if not follow and (key := _command(text)):
        candidates = operations.candidates(key, query.service)
        if len(candidates) == 1 and not query.operation_source_id:
            return finish("operation")
    if not all_services:
        return finish("scoped")
    if not follow:
        if not candidates:
            candidates = tuple(operation_candidates(text, corpus.documents))
        if len(candidates) > 1 or query.operation_source_id:
            return finish("clarify")
        if dependency_question(text) and not checkout_flow(text):
            return finish("dependencies")
    tests = follow and follow.kind == "tests"
    if not tests and (questions := investigation_questions(query)):
        return finish("investigate", questions)
    return finish("cross_service", decompose(query, named), not tests and synthesis_requested(text))
