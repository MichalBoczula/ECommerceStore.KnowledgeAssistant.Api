"""Bounded one-hop expansion through explicit, same-snapshot operation relationships."""

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.services.evidence_catalog import (
    intent,
    is_get_lookup,
    lookup_contracts,
    requests_http_response,
)
from knowledge_assistant.domain.faq import (
    exact_faq_examples,
    faq_aliases,
    operation_example,
    question_key,
)
from knowledge_assistant.domain.models import Corpus, Document


def expand_context(
    hits: list[Document], corpus: Corpus, query: Query, limit: int
) -> list[Document]:
    scoped = [
        doc
        for doc in corpus.documents
        if doc.source.service == query.service and doc.source.snapshot_id == query.snapshot_id
    ]
    question = question_key(query.question)
    matched_faq = [
        doc
        for doc in scoped
        if any(question_key(alias) == question for alias in faq_aliases(doc).values())
    ]
    contracts = lookup_contracts(query.question, scoped)
    validation_requested = intent(query.question).validation
    references = [example for doc in matched_faq for example in exact_faq_examples(doc, question)]
    if not references and len(contracts) == 1 and not validation_requested:
        references = operation_example(contracts[0])
    example_ids = {reference["executionDocumentId"] for reference in references}
    examples = [doc for doc in scoped if doc.id in example_ids and doc.kind == "execution"]
    if len(contracts) == 1 and requests_http_response(query.question):
        # Reviewed examples win ties. Add at most one observed execution per status.
        by_status = {}
        for doc in [*examples, *scoped]:
            if doc.kind != "execution" or doc.payload.get("responseEvidence") != "verified":
                continue
            response = doc.payload["observedResponse"]
            if response["operationId"] == contracts[0].operation_id:
                by_status.setdefault(response["statusCode"], doc)
        selected = [by_status[code] for code in sorted(by_status)[:3]]
        examples.extend(selected)
        # Keep the compiled case (including tables) separate from the observed steps.
        definitions = {d.id: d for d in scoped if d.kind == "scenario"}
        for run in selected:
            ids = run.payload.get("scenarioDocumentIds", [])
            case = definitions.get(ids[0]) if len(ids) == 1 else None
            if case and run.id in case.payload.get("executionDocumentIds", []):
                examples.append(case)
    if contracts:
        if is_get_lookup(query.question) and len(contracts) == 1:
            operation = contracts[0].operation_id
            linked = [
                d
                for d in scoped
                if d.kind in {"scenario", "execution"}
                and operation
                and operation in d.payload.get("operationIds", [])
            ]
            linked.sort(key=lambda d: (d.kind != "execution", d.id))
            return list({d.id: d for d in [*contracts, *examples, *linked]}.values())[:limit]
        if not validation_requested:
            return list({d.id: d for d in [*contracts, *matched_faq, *examples]}.values())[:limit]
        operations = {doc.operation_id for doc in contracts if doc.operation_id}
        policies = [
            doc
            for doc in scoped
            if doc.kind == "validation"
            and operations.intersection(doc.payload.get("operationIds", []))
        ]
        links = [
            doc
            for doc in scoped
            if doc.kind == "operation_links" and doc.operation_id in operations
        ]
        return list(
            {d.id: d for d in [*contracts, *policies, *matched_faq, *examples, *links]}.values()
        )[:limit]
    if not hits and not matched_faq:
        return []
    seeds = list({doc.id: doc for doc in [*matched_faq, *hits]}.values())[: max(1, limit // 2)]
    operations = {op for doc in seeds for op in doc.payload.get("operationIds", [])}
    operations.update(d.operation_id for d in seeds if d.operation_id)
    related_ids = {identity for d in seeds for identity in d.payload.get("relatedDocumentIds", [])}
    related_ids.update(
        identity for doc in matched_faq for identity in doc.payload.get("executionDocumentIds", [])
    )
    candidates = [
        d
        for d in scoped
        if (
            d.id in related_ids
            or operations & set(d.payload.get("operationIds", []))
            or d.operation_id in operations
        )
    ]
    priority = {
        "api_contract": 0,
        "validation": 1,
        "flow": 2,
        "operation_links": 3,
        "scenario": 4,
        "execution": 5,
    }
    candidates.sort(key=lambda d: (priority[d.kind], d.id))
    result, seen = [], set()
    for doc in [*matched_faq, *examples, *seeds, *candidates, *hits]:
        if doc.id not in seen:
            seen.add(doc.id)
            result.append(doc)
        if len(result) == limit:
            break
    return result
