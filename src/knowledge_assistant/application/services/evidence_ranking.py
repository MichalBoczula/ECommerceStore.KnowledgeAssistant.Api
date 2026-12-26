"""Order already selected evidence without retrieving or authorizing new sources."""

import re

from knowledge_assistant.domain.faq import faq_aliases, matches_faq, question_key
from knowledge_assistant.domain.faq_support import checkout_faq, webhook_evidence
from knowledge_assistant.domain.models import Document
from knowledge_assistant.domain.semantic import words
from knowledge_assistant.domain.semantic.payment_focus import payment_focus, payment_support
from knowledge_assistant.domain.semantic.rewrite import lexical_query
from knowledge_assistant.domain.text import FORMAT_TERMS, tokens

from .answer_mapping import AnswerMapping, Profile
from .evidence_catalog import Intent
from .evidence_projection import PRODUCT_DETAILS
from .source_hierarchy import prioritize_sources


def _reserved(question: str, documents: list[Document]) -> dict[str, int]:
    """Protect selected operations and reviewed groups from byte-budget eviction."""
    first = documents[0]
    primary, supporting = set(), set()
    if first.source.service == "payments" and (
        focus := payment_focus(question, documents, first.source.snapshot_id)
    ):
        primary.add(focus.id)
        supporting.update(d.id for d in payment_support(question, focus, documents))
    if (
        first.kind == "api_contract"
        and first.source.service == "products"
        and first.operation_id in PRODUCT_DETAILS
    ):
        primary.add(first.id)
    if any(
        d.kind == "api_contract" and d.operation_id == "receiveStripeWebhook" for d in documents
    ):
        group = webhook_evidence(question, documents)
        if group:
            primary.add(group[0].id)
            supporting.update(d.id for d in group[1:])
    for doc in documents:
        if faq_id := checkout_faq(question, doc):
            primary.add(doc.id)
            supporting.update(doc.payload["faqSupportingIds"][faq_id])
    return {**dict.fromkeys(supporting, 1), **dict.fromkeys(primary, 2)}


def _terms(text: str) -> set[str]:
    # Preserve whole Polish words. The identifier tokenizer also splits camelCase.
    parts = re.findall(r"[^\W_]+", text)
    ascii_text = " ".join(w for w in parts if w.isascii())
    return (tokens(ascii_text) | {w.casefold() for w in parts if not w.isascii()}) - FORMAT_TERMS


def _rule_match(doc: Document, terms: set[str]) -> bool:
    # Field names can occur in the description rather than the parent DTO name.
    rules = doc.payload.get("normalizedRules")
    if rules is None:
        value = doc.payload.get("value")
        rules = value.get("rules", []) if isinstance(value, dict) else []
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        if terms & _terms(str(rule.get("field", ""))):
            return True
        description = str(rule.get("description", ""))
        if any(
            part.casefold() in terms for part in re.findall(r"\b[A-Z][A-Z0-9]{1,}\b", description)
        ):
            return True
    return False


def rank_evidence(
    question: str, documents: list[Document], requested: Intent, mapping: AnswerMapping | None
) -> list[Document]:
    """Sort by exact FAQ, reviewed group role, then additive relevance.

    Sorting is stable. No search scores, benchmark labels or model calls are required.
    """
    if len(documents) < 2:
        return documents
    key = question_key(question)
    reserved = _reserved(question, documents)
    exact = {d.id for d in documents if matches_faq(d, key)}
    profile = mapping.profile if mapping else None
    explicit = set(words(question))
    terms = {
        service: _terms(lexical_query(question, service))
        for service in {doc.source.service for doc in documents}
    }
    # An operation ID is meaningful only inside its service and snapshot.
    anchors = {
        (d.source.service, d.source.snapshot_id, d.operation_id)
        for index, d in enumerate(documents)
        if d.kind == "api_contract"
        and d.operation_id
        and (index == 0 or d.id in reserved or d.operation_id.casefold() in explicit)
    }

    def score(item: tuple[int, Document]) -> tuple[bool, int, float]:
        index, doc = item
        # A reciprocal position prior keeps a strong first hit ahead of generic
        # kind preferences. Lower-ranked candidates can compete on specific cues.
        value = 24 / (index + 2)
        query = terms[doc.source.service]
        value += min(3, len(query & _terms(doc.title))) / 2
        # The strongest alias counts once, irrespective of how many FAQs share a contract.
        overlap = max(
            (len(query & _terms(alias)) for alias in faq_aliases(doc).values()), default=0
        )
        value += min(3, overlap)
        if doc.operation_id and doc.operation_id.casefold() in explicit:
            value += 12
        if (doc.source.service, doc.source.snapshot_id, doc.operation_id) in anchors or any(
            (doc.source.service, doc.source.snapshot_id, op) in anchors
            for op in doc.payload.get("operationIds") or []
            if isinstance(op, str)
        ):
            value += 2
        if doc.kind == "api_contract":
            value += 14 if requested.contract else 2
        elif doc.kind == "validation":
            value += 12 if requested.validation else 0
            if _rule_match(doc, query):
                value += 7
        elif doc.kind in {"scenario", "execution"}:
            if profile == Profile.TESTS:
                value += 12
            elif profile == Profile.FAILURE:
                value += 2
        elif doc.kind == "flow" and profile in {Profile.FLOW, Profile.CROSS_SERVICE}:
            value += 8
        return doc.id in exact, reserved.get(doc.id, 0), value

    ranked = [doc for _, doc in sorted(enumerate(documents), key=score, reverse=True)]
    protected = set(reserved) | exact
    return prioritize_sources(
        question, ranked, documents[0], requested, mapping, protected, explicit
    )
