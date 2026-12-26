"""Bind a Payments question to one reviewed group without using benchmark IDs."""

from .faq import faq_aliases, faq_allure_examples, question_key, supporting_sources
from .models import Document
from .semantic.conditions import interpret
from .semantic.conditions import matches as matches_condition
from .semantic.topics import checkout_topic, webhook_topic


def checkout_faq(question: str, primary: Document) -> str | None:
    if (
        primary.source.service != "payments"
        or primary.operation_id != "createOrderCheckout"
        or primary.kind != "api_contract"
        or not primary.payload.get("faqSupportingIds")
    ):
        return None
    aliases = faq_aliases(primary)
    key = question_key(question)
    exact = [k for k, q in aliases.items() if question_key(q) == key]
    if exact:
        matches = exact
    else:
        topic = checkout_topic(question)
        if not topic:
            return None
        matches = [
            k
            for k, q in aliases.items()
            if k in primary.payload["faqSupportingIds"] and checkout_topic(q) == topic
        ]
    if len(matches) != 1:
        return None
    return matches[0] if matches[0] in primary.payload["faqSupportingIds"] else None


def checkout_evidence(
    question: str, primary: Document, by_id: dict[str, Document]
) -> list[Document]:
    key = checkout_faq(question, primary)
    if not key:
        return []
    support = supporting_sources(primary, key, by_id)
    return [primary, *support] if support else []


def webhook_evidence(question: str, scoped: list[Document]) -> list[Document]:
    """Use only the current service's reviewed aliases and explicit scenario links."""
    topic = webhook_topic(question)
    if not topic:
        return []
    contracts = [
        d
        for d in scoped
        if d.kind == "api_contract"
        and d.operation_id == "receiveStripeWebhook"
        and d.source.service == "payments"
    ]
    if len(contracts) != 1:
        return []
    contract = contracts[0]
    matches = [
        (d, key)
        for d in scoped
        if d.source.service == contract.source.service
        and d.source.snapshot_id == contract.source.snapshot_id
        and (
            d == contract
            or (
                d.kind == "scenario"
                and contract.operation_id in (d.payload.get("operationIds") or [])
            )
        )
        for key, alias in faq_aliases(d).items()
        if webhook_topic(alias) == topic
    ]
    if len(matches) != 1:
        return []
    primary, key = matches[0]
    documents = [primary, contract] if primary != contract else [contract]
    # This path bypasses general FAQ expansion. Ranking may see only a subset
    # of the pinned documents, so never require or invent an absent alternative.
    condition = interpret(question)
    alternatives = primary.payload.get("faqAlternativeIds", {}).get(key, [])
    for doc in scoped:
        if (
            doc.id in alternatives
            and doc.kind == "scenario"
            and doc.source.service == contract.source.service
            and doc.source.snapshot_id == contract.source.snapshot_id
            and contract.operation_id in (doc.payload.get("operationIds") or [])
            and (not condition or matches_condition(condition, doc))
            and doc not in documents
        ):
            documents.append(doc)
    # Scenario definitions describe expectations even when the execution is unavailable.
    for ref in faq_allure_examples(primary).get(key, []):
        if ref["coverage"] != "direct":
            continue
        cases = [
            d
            for d in scoped
            if d.kind == "scenario"
            and d.source.service == contract.source.service
            and d.source.snapshot_id == contract.source.snapshot_id
            and ref["scenarioId"] in (d.payload.get("scenarioIds") or [])
        ]
        if len(cases) == 1 and cases[0] not in documents:
            documents.append(cases[0])
    return documents
