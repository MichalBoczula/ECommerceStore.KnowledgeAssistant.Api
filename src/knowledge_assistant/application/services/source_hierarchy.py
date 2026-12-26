"""Prioritize evidence for a claim inside an already retrieved operation."""

from knowledge_assistant.domain.models import Document
from knowledge_assistant.domain.semantic.conditions import interpret, matches

from .answer_mapping import AnswerMapping, Profile
from .evidence_catalog import Intent


def _operations(doc: Document) -> set[str]:
    ids = {op for op in doc.payload.get("operationIds") or [] if isinstance(op, str) and op}
    if doc.operation_id:
        ids.add(doc.operation_id)
    return ids


def _linked_run(case: Document, run: Document) -> bool:
    # A shared operation, display name or status does not establish a test run.
    return run.payload.get("scenarioDocumentIds") == [case.id] and run.id in (
        case.payload.get("executionDocumentIds") or []
    )


def prioritize_sources(
    question: str,
    ranked: list[Document],
    lead: Document,
    requested: Intent,
    mapping: AnswerMapping | None,
    protected: set[str],
    explicit: set[str],
) -> list[Document]:
    """Promote one representative per requested role, preserving other rank order."""
    sections = set(mapping.sections) if mapping else set()
    profile = mapping.profile if mapping else None
    named = [
        doc
        for doc in ranked
        if doc.kind == "api_contract"
        and doc.operation_id
        and doc.operation_id.casefold() in explicit
    ]
    if len(named) > 1:
        return ranked
    anchor = named[0] if named else lead
    ops = _operations(anchor)
    if len(ops) != 1:
        return ranked
    related = [
        d
        for d in ranked
        if d.source.service == anchor.source.service
        and d.source.snapshot_id == anchor.source.snapshot_id
        and ops & _operations(d)
    ]
    contract = next((d for d in related if d.kind == "api_contract"), None)
    policy = next(
        (
            d
            for d in related
            if d.kind == "validation" and d.payload.get("policyRole") == "referenced"
        ),
        None,
    )
    flow = next((d for d in related if d.kind == "flow"), None)
    cases = [d for d in related if d.kind == "scenario"]
    runs = [d for d in related if d.kind == "execution" and d.payload.get("status")]
    condition = interpret(question) if cases or runs else None
    if condition:
        cases = [d for d in cases if matches(condition, d)]
        if profile == Profile.TESTS:
            runs = [
                r for r in runs if matches(condition, r) or any(_linked_run(c, r) for c in cases)
            ]

    preferred: list[Document | None] = []
    if profile == Profile.TESTS:
        case = next(iter(cases), None)
        run = next(iter(runs), None)
        if "executions" in sections:
            if run:
                case = next((c for c in cases if _linked_run(c, run)), None)
            preferred.extend([run, case])
        elif case:
            run = next((r for r in runs if _linked_run(case, r)), None)
            if "scenarios" in sections or condition or run:
                preferred.extend([case, run])
    if requested.contract and requested.validation:
        # Keep the stronger signal first for combined contract + rules questions.
        preferred.extend(d for d in related if d is contract or d is policy)
    elif requested.validation:
        preferred.append(policy)
    elif requested.contract:
        preferred.append(contract)
    if "flow" in sections or profile == Profile.CROSS_SERVICE:
        preferred.append(flow)
    if profile != Profile.TESTS:
        # A condition is supporting evidence, not a substitute for an applicable
        # contract or rule. Preserve the leading business source for implicit intent.
        if not any(preferred):
            preferred.append(ranked[0])
            if profile == Profile.FLOW:
                preferred.append(flow)
        if condition and cases:
            preferred.append(cases[0])
        if profile == Profile.OPERATION and lead.kind == "scenario" and ranked[0] is lead:
            preferred.append(contract)

    # Keep exact FAQ matches and reviewed bundles ahead of ordinary promotions.
    priority = dict.fromkeys(d.id for d in preferred if d and d.id not in protected)
    if not priority:
        return ranked
    order = {identity: i for i, identity in enumerate(priority)}
    return sorted(ranked, key=lambda d: -1 if d.id in protected else order.get(d.id, len(order)))
