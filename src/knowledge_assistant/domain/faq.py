from .errors import EvidenceVerificationError
from .models import Document


def faq_aliases(document: Document) -> dict[str, str]:
    return document.payload.get("faqAliases", {})


def faq_allure_examples(document: Document) -> dict[str, list[dict]]:
    return document.payload.get("faqAllureExamples", {})


def question_key(question: str) -> str:
    return " ".join(question.casefold().split()).rstrip("?.!")


def exact_faq_examples(document: Document, normalized_question: str) -> list[dict]:
    entries = faq_allure_examples(document)
    for faq_id, alias in faq_aliases(document).items():
        if question_key(alias) == normalized_question:
            return entries.get(faq_id, [])
    return []


def operation_example(document: Document) -> list[dict]:
    for references in faq_allure_examples(document).values():
        for example in references:
            if example["coverage"] == "direct" and example["executionDocumentId"]:
                return [{**example, "coverage": "related"}]
    return []


def matches_faq(document: Document, key: str) -> bool:
    return any(question_key(alias) == key for alias in faq_aliases(document).values())


def alternative_sources(
    primary: Document, faq_id: str, by_id: dict[str, Document]
) -> list[Document]:
    """Resolve only reviewed links belonging to this FAQ in the active scope."""
    return _links(primary, faq_id, by_id, "faqAlternativeIds", 4)


def supporting_sources(
    primary: Document, faq_id: str, by_id: dict[str, Document]
) -> list[Document]:
    """These documents complement the primary. They cannot replace it."""
    return _links(primary, faq_id, by_id, "faqSupportingIds", 5)


def _links(
    primary: Document, faq_id: str, by_id: dict[str, Document], field: str, limit: int
) -> list[Document]:
    links = primary.payload.get(field, {})
    if not isinstance(links, dict):
        raise EvidenceVerificationError("Invalid FAQ links")
    ids = links.get(faq_id, [])
    if not isinstance(ids, list) or len(ids) > limit or not all(isinstance(i, str) for i in ids):
        raise EvidenceVerificationError("Invalid FAQ links")
    result = []
    seen = {primary.id}
    for identity in ids:
        doc = by_id.get(identity)
        if (
            doc is None
            or identity in seen
            or doc.source.service != primary.source.service
            or doc.source.snapshot_id != primary.source.snapshot_id
        ):
            raise EvidenceVerificationError("Invalid FAQ link")
        seen.add(identity)
        result.append(doc)
    return result
