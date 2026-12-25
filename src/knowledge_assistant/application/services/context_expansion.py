"""Bounded one-hop expansion through explicit, same-snapshot operation relationships."""

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.services.evidence_catalog import (
    intent,
    is_get_lookup,
    lookup_contracts,
    requests_http_response,
)
from knowledge_assistant.domain.faq import (
    alternative_sources,
    exact_faq_examples,
    faq_aliases,
    operation_example,
    question_key,
)
from knowledge_assistant.domain.faq_relevance import preferred_match
from knowledge_assistant.domain.faq_support import checkout_evidence, webhook_evidence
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
    exact = [
        (doc, key)
        for doc in scoped
        for key, alias in faq_aliases(doc).items()
        if question_key(alias) == question
    ]
    matched_faq = [doc for doc, _ in exact]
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
    if query.service == "payments" and "/" not in query.question:
        webhook = webhook_evidence(query.question, scoped)
        if (
            webhook
            and (not contracts or all(d in webhook for d in contracts))
            and (not exact or exact[0][0] == webhook[0])
        ):
            return list({d.id: d for d in [*webhook, *examples, *hits]}.values())[:limit]
        primaries = [
            d
            for d in scoped
            if d.kind == "api_contract"
            and d.operation_id == "createOrderCheckout"
            and d.payload.get("faqSupportingIds")
        ]
        primary = primaries[0] if len(primaries) == 1 else None
        if (
            primary is not None
            and (not contracts or contracts == [primary])
            and (not exact or primary in matched_faq)
        ):
            bundle = checkout_evidence(query.question, primary, {d.id: d for d in scoped})
            if bundle:
                return list({d.id: d for d in [*bundle, *examples, *hits]}.values())[:limit]
    if contracts and not (
        exact and exact[0][0].payload.get("faqAlternativeIds", {}).get(exact[0][1])
    ):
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
    match = exact[0] if exact else preferred_match(question, scoped, hits)
    anchors = [match[0]] if match else []
    if match and match[1]:
        anchors.extend(alternative_sources(match[0], match[1], {d.id: d for d in scoped}))
    seeds = list({doc.id: doc for doc in [*anchors, *hits]}.values())[: max(1, limit // 2)]
    # Keep the originating retrieval rank when several operations compete for space.
    operation_rank: dict[str, int] = {}
    related_rank: dict[str, int] = {}
    for rank, seed in enumerate(seeds):
        if seed.operation_id:
            operation_rank.setdefault(seed.operation_id, rank)
        for op in seed.payload.get("operationIds", []):
            operation_rank.setdefault(op, rank)
        for identity in seed.payload.get("relatedDocumentIds", []):
            related_rank.setdefault(identity, rank)
        if seed in matched_faq:
            for identity in seed.payload.get("executionDocumentIds", []):
                related_rank.setdefault(identity, rank)
    priority = {
        "api_contract": 0,
        "validation": 1,
        "flow": 2,
        "operation_links": 3,
        "scenario": 4,
        "execution": 5,
    }
    if validation_requested:
        priority.update(validation=0, api_contract=1)
    ranked = []
    hit_rank = {doc.id: index for index, doc in enumerate(hits)}
    for doc in scoped:
        rank = min(related_rank.get(doc.id, limit), operation_rank.get(doc.operation_id, limit))
        for op in doc.payload.get("operationIds", []):
            rank = min(rank, operation_rank.get(op, limit))
        if rank < limit:
            ranked.append(
                ((priority[doc.kind], rank, hit_rank.get(doc.id, len(hits)), doc.id), doc)
            )
    candidates = [doc for _, doc in sorted(ranked, key=lambda pair: pair[0])]
    result, seen = [], set()
    for doc in [*anchors, *examples, *seeds, *candidates, *hits]:
        if doc.id not in seen:
            seen.add(doc.id)
            result.append(doc)
        if len(result) == limit:
            break
    return result
