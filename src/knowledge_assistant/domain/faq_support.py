"""Bind a checkout question to one reviewed group without using benchmark IDs."""

from .faq import faq_aliases, question_key, supporting_sources
from .models import Document
from .semantic.topics import checkout_topic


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
