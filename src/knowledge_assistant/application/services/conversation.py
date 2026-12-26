"""Stateless follow-ups. Previous questions are search hints, never evidence."""

import re
from dataclasses import dataclass

from knowledge_assistant.domain.models import Document
from knowledge_assistant.domain.semantic.conditions import interpret, matches

from ..contracts import Answer, Conversation, Query
from ..errors import ResourceNotFoundError, SnapshotNotActiveError
from ..planning import AnswerPlan, PlanSection
from .query_planning import choose_operation, mentions_failure, polish_question

_FAILURE = re.compile(
    r"(?:what (?:happens )?if (?:it|that|this|the (?:operation|request|payment)) "
    r"(?:fails?|times out|is (?:declined|rejected))|what (?:can|could) go wrong|"
    r"(?:co )?(?:je[śs]li|gdy|je[zż]eli) (?:to |si[eę] |ona |on )?"
    r"(?:si[eę] nie uda|si[eę] nie powiedzie|nie powiedzie|nie uda|zawiedzie|"
    r"zako[nń]czy si[eę] b[łl][eę]dem))",
    re.I,
)
_TESTS = re.compile(
    r"(?:(?:show|list)(?: me)? (?:those |these |the |related |its )?(?:automated )?"
    r"(?:tests?|scenarios?)|"
    r"is (?:this|that|it)(?: scenario)? (?:covered by (?:automated )?tests|tested)|"
    r"poka[zż] (?:mi )?(?:te |powi[aą]zane )?(?:testy|scenariusze)|"
    r"czy (?:mamy na to test\w*|to jest testowane))",
    re.I,
)
_RESPONSE = re.compile(
    r"(?:(?:(?:show|give)(?: me)? (?:the |its )?|poka[zż] (?:mi )?)?"
    r"(?:json )?(?:response|odpowied[zź])(?: json| body| schema)?)",
    re.I,
)
_SHOW = r"(?:(?:show|give)(?: me)? (?:the |its )?|poka[zż] (?:mi )?)?"
_REQUEST = re.compile(
    _SHOW + r"(?:request(?: body| schema| json)?|schemat (?:żądania|zadania)|treść żądania)", re.I
)
_VALIDATION = re.compile(
    _SHOW + r"(?:validation(?: rules)?|walidacj[eę]|(?:reguły|zasady) walidacji)", re.I
)
_OPERATION_TOPICS = {
    "response": "response",
    "request": "request schema",
    "validation": "contract, validation",
}
_CONDITION = re.compile(
    r"(?:what if|what happens when|co je[śs]li|co gdy|gdy) (?:the )?"
    r"(?P<field>[\w.-]+)\s*(?:is|equals|=|wynosi|jest|ma warto[śs][ćc])\s*(?P<value>[-\w.]+)",
    re.I,
)


def intent(text: str) -> str:
    q = re.sub(r"^(?:and |a |please )", "", " ".join(text.split()), flags=re.I).rstrip("?.!")
    for name, pattern in (
        ("failure", _FAILURE),
        ("tests", _TESTS),
        ("response", _RESPONSE),
        ("request", _REQUEST),
        ("validation", _VALIDATION),
        ("condition", _CONDITION),
    ):
        if pattern.fullmatch(q):
            return name
    if (
        "/" not in q
        and re.match(r"^(?:what (?:happens )?(?:if|when)|co (?:jeśli|gdy|jeżeli)|gdy) ", q, re.I)
        and interpret(q)
    ):
        return "condition"
    return ""


@dataclass(frozen=True)
class FollowUp:
    query: Query
    operation: Document | None
    kind: str
    candidates: list[Document]
    constraint: str

    def linked_tests(
        self, selected: list[Document], docs: list[Document], query: Query, limit: int
    ) -> list[Document]:
        targets = {
            op.operation_id
            for op in ([self.operation] if self.operation else self.candidates)
            if op.source.service == query.service and op.operation_id
        }
        if not targets:
            return selected
        linked = [
            doc
            for doc in docs
            if doc.source.service == query.service
            and doc.source.snapshot_id == query.snapshot_id
            and doc.kind in {"scenario", "execution"}
            and targets.intersection(doc.payload.get("operationIds") or [])
        ]
        matches = self.select(linked)
        return list({d.id: d for d in [*selected, *matches]}.values())[:limit]

    def select(self, docs: list[Document]) -> list[Document]:
        if self.kind != "tests":
            if not self.operation:
                return docs
            op = self.operation
            return [
                d
                for d in docs
                if d.id == op.id or op.operation_id in (d.payload.get("operationIds") or [])
            ]
        targets = [self.operation] if self.operation else self.candidates
        allowed = {(d.source.service, d.operation_id) for d in targets}
        # Legacy snapshots store explicit operation -> Gherkin tag mappings.
        # Only trust mappings found in this retrieval, never infer from a test title.
        tags = set()
        for link in docs:
            if link.kind != "operation_links" or link.operation_id:
                continue
            mapping = link.payload.get("value")
            if not isinstance(mapping, dict):
                continue
            for operation, refs in mapping.items():
                if (link.source.service, operation) in allowed and isinstance(refs, list):
                    tags.update(ref.lstrip("@") for ref in refs if isinstance(ref, str) and ref)
        tests = []
        for doc in docs:
            if doc.kind not in {"scenario", "execution"}:
                continue
            ids = doc.payload.get("operationIds") or []
            if not allowed or any((doc.source.service, op) in allowed for op in ids):
                tests.append(doc)
            elif (
                not ids
                and doc.kind == "scenario"
                and any(
                    isinstance(t, str) and t.lstrip("@") in tags
                    for t in doc.payload.get("tags", [])
                )
            ):
                tests.append(doc)
        if not self.constraint:
            return tests
        condition = interpret(self.constraint)
        matching = [
            d
            for d in tests
            if (matches(condition, d) if condition else _matches_constraint(d, self.constraint))
        ]
        cases = {d.id: d for d in matching if d.kind == "scenario"}
        return [
            d
            for d in tests
            if d in matching
            or (
                d.kind == "execution"
                and len(ids := d.payload.get("scenarioDocumentIds") or []) == 1
                and ids[0] in cases
                and d.id in (cases[ids[0]].payload.get("executionDocumentIds") or [])
            )
        ]


def _matches_constraint(doc: Document, constraint: str) -> bool:
    # Allure's own "failed" status does not establish a business failure case.
    if doc.kind == "execution":
        steps = [
            str(s.get("name") or "") for s in doc.payload.get("steps") or [] if isinstance(s, dict)
        ]
        content = " ".join([doc.title, str(doc.payload.get("description", "")), *steps])
    else:
        steps = [
            str(step.get("text") or "")
            for step in doc.payload.get("steps") or []
            if isinstance(step, dict)
        ]
        content = "\n".join([doc.title, doc.content, *steps])
    if intent(constraint) == "failure":
        return mentions_failure(content)
    if match := _CONDITION.search(constraint.rstrip("?.!")):
        field, value = map(re.escape, match.groups())
        return bool(
            re.search(
                rf"\b{field}\b[\s:=\"']*(?:(?:is|equals|wynosi|jest)\s+)?{value}(?!\w|[.,]\d)",
                content,
                re.I,
            )
        )
    return True


def resolve(query: Query, docs: list[Document], mode: str, demo: bool) -> FollowUp | Answer | None:
    context = query.conversation
    if not context or context.service != query.service:
        return None
    if context.snapshot_id != query.snapshot_id:
        raise SnapshotNotActiveError()
    kind = intent(query.question)
    if not kind:
        return None
    ids = set(context.operation_source_ids)
    candidates = [
        d
        for d in docs
        if d.kind == "api_contract"
        and d.operation_id
        and d.source.id in ids
        and d.source.snapshot_id == query.snapshot_id
        and query.service in ("all", d.source.service)
    ]
    if (
        len(ids) != len(context.operation_source_ids)
        or len(candidates) != len(ids)
        or {d.source.id for d in candidates} != ids
    ):
        raise ResourceNotFoundError()
    if not candidates and kind in {"request", "validation"}:
        return None
    operation = None
    if len(candidates) == 1 and not query.operation_source_id:
        operation = candidates[0]
    elif kind != "tests" or query.operation_source_id:
        choice = choose_operation(query, candidates, mode, demo)
        if isinstance(choice, Answer):
            choice.conversation = context
            return choice
        operation = choice
    route = f"{operation.payload['method']} {operation.payload['path']}" if operation else ""
    if operation and kind in _OPERATION_TOPICS:
        text = f"{route}, {_OPERATION_TOPICS[kind]}"
    else:
        # Keep the new question intact even when the previous topic filled the input.
        current = query.question
        prefix = f"{route} {operation.operation_id}\n" if operation else ""
        previous = context.last_question if kind == "tests" else ""
        history = "\n".join(dict.fromkeys(t for t in (previous, context.topic) if t))
        room = max(0, 4000 - len(current) - 1)
        text = ((prefix + history)[:room] + "\n" + current).strip()
    return FollowUp(
        query.model_copy(
            update={
                "service": operation.source.service if operation else query.service,
                "operation_source_id": None,
                "conversation": None,
                "question": text,
            }
        ),
        operation,
        kind,
        candidates,
        query.question if kind == "condition" else context.last_question,
    )


def remember(query: Query, answer: Answer, follow: FollowUp | None, docs: list[Document]) -> Answer:
    if (answer.status == "not_found" and not follow) or answer.clarification_options:
        return answer
    previous = query.conversation if follow else None
    if previous:
        identities = (
            [follow.operation.source.id] if follow.operation else previous.operation_source_ids
        )
    else:
        cited = {s.id for s in answer.sources}
        related = {
            (d.source.service, op)
            for d in docs
            if d.source.id in cited
            for op in (d.payload.get("operationIds") or [])
            if isinstance(op, str)
        }
        identities = [
            d.source.id
            for d in docs
            if d.kind == "api_contract"
            and d.operation_id
            and (d.source.id in cited or (d.source.service, d.operation_id) in related)
        ]
    if len(identities) > 50 or any(len(i) > 200 for i in identities):
        return answer
    constraint = previous.last_question if previous else ""
    if not previous and len(identities) == 1 and interpret(query.question):
        constraint = query.question
    if follow and follow.kind in {"failure", "condition"}:
        constraint = query.question
    answer.conversation = Conversation(
        service=query.service,
        snapshot_id=query.snapshot_id,
        topic=previous.topic if previous else query.question,
        last_question=constraint,
        operation_source_ids=identities,
    )
    return answer


def plan_tests(documents: list[Document], question: str) -> AnswerPlan:
    tests = [d for d in documents if d.kind in {"scenario", "execution"}]
    sections = [
        PlanSection(
            type="scenario",
            title=d.title,
            text="",
            rule_ids=[],
            document_id=d.id,
            generated_example_json=None,
            source_ids=[d.source.id],
        )
        for d in tests[:12]
    ]
    notes = []
    if len(tests) > 12:
        notes.append("Showing only the first 12 retrieved test records.")
    elif not tests:
        notes.append(
            "Brak powiązanych testów w wynikach."
            if polish_question(question)
            else "No linked tests were found in the retrieved evidence."
        )
    return AnswerPlan(
        status="not_found" if not tests else "partial" if len(tests) > 12 else "answered",
        sections=sections,
        limitations=notes,
    )
