"""Bounded, explicit evidence catalog for model selection, without full payload duplication."""

from dataclasses import dataclass

from knowledge_assistant.application.planning import AnswerPlan
from knowledge_assistant.application.services.answer_mapping import AnswerMapping, Profile
from knowledge_assistant.application.services.evidence_catalog import Intent, intent
from knowledge_assistant.application.services.evidence_projection import (
    MAX_DOCUMENT_BYTES,
    MAX_INPUT_BYTES,
    PRODUCT_DETAILS,
    empty_body,
    encoded,
    project,
)
from knowledge_assistant.application.services.evidence_projection import (
    schema_context as schema_context,
)
from knowledge_assistant.domain.errors import ModelSelectionError
from knowledge_assistant.domain.faq import matches_faq, question_key
from knowledge_assistant.domain.faq_support import checkout_faq, webhook_evidence
from knowledge_assistant.domain.models import Document


@dataclass
class EvidenceContext:
    body: dict
    document_sources: dict[str, str]
    source_ids: set[str]
    rules: dict[str, set[str]]
    example_ids: set[str]
    documented_examples: set[str]
    limited: bool
    dropped_documents: bool = False

    def check(self, plan: AnswerPlan) -> AnswerPlan:
        plan = plan.model_copy(deep=True)
        if plan.status == "not_found" and plan.sections:
            raise ModelSelectionError("Not-found model output contains sections")
        for section in plan.sections:
            if section.type == "explanation" and not section.source_ids:
                raise ModelSelectionError("Missing explanation source")
            if section.type != "validation" and section.rule_ids:
                raise ModelSelectionError("Unexpected rule labels")
            if section.type != "api_contract" and section.generated_example_json is not None:
                raise ModelSelectionError("Unexpected generated example")
            if any(source not in self.source_ids for source in section.source_ids):
                raise ModelSelectionError("Model cites evidence outside its supplied context")
            if section.document_id is not None and section.document_id not in self.document_sources:
                raise ModelSelectionError(
                    "Model references an artifact outside its supplied context"
                )
            if (
                section.document_id is not None
                and section.type != "explanation"
                and not section.source_ids
            ):
                # The verified document is the source of every artifact-backed section.
                section.source_ids = [self.document_sources[section.document_id]]
            if any(
                rule not in self.rules.get(section.document_id, set()) for rule in section.rule_ids
            ):
                raise ModelSelectionError("Model selected a rule absent from its supplied context")
            if (
                section.generated_example_json is not None
                and section.document_id not in self.example_ids
            ):
                section.generated_example_json = None
                if section.document_id not in self.documented_examples:
                    plan.limitations.append(
                        "Generated example omitted because its complete schema "
                        "was not available in model context."
                    )
                    if plan.status == "answered":
                        plan.status = "partial"
        if self.limited:
            cited = {source for section in plan.sections for source in section.source_ids}
            incomplete = self.dropped_documents or any(
                row["contentLimited"] and row["sourceId"] in cited for row in self.body["evidence"]
            )
            if plan.status == "answered" and (incomplete or plan.limitations):
                plan.status = "partial"
            plan.limitations.append(
                "Model context omitted some retrieved content; this answer "
                "uses the supplied subset."
            )
        return plan


def build_context(
    question: str, documents: list[Document], mapping: AnswerMapping | None = None
) -> EvidenceContext:
    requested = intent(question)
    if mapping:
        requested = Intent(
            requested.validation
            or mapping.profile == Profile.VALIDATION
            or "validation" in mapping.sections,
            requested.contract
            or bool({"request", "response", "contract"}.intersection(mapping.sections)),
        )
    body = empty_body(question, requested)
    result = EvidenceContext(body, {}, set(), {}, set(), set(), False)
    priority = {
        "api_contract": 0 if requested.contract else 3,
        "validation": 1 if requested.validation else 3,
    }
    if mapping:
        if mapping.profile == Profile.TESTS:
            priority.update(scenario=0, execution=0)
        elif mapping.profile in (Profile.FLOW, Profile.CROSS_SERVICE, Profile.FAILURE):
            priority["flow"] = 0
    key = question_key(question)
    # Keep the selected operation under byte pressure from verbose scenarios.
    reserved = set()
    if (
        documents
        and documents[0].kind == "api_contract"
        and documents[0].source.service == "products"
        and documents[0].operation_id in PRODUCT_DETAILS
    ):
        reserved.add(documents[0].id)
    if any(
        d.kind == "api_contract" and d.operation_id == "receiveStripeWebhook" for d in documents
    ):
        reserved.update(d.id for d in webhook_evidence(question, documents))
    for doc in documents:
        if faq_id := checkout_faq(question, doc):
            reserved.add(doc.id)
            reserved.update(doc.payload["faqSupportingIds"][faq_id])
    ordered = sorted(
        documents,
        key=lambda d: (not matches_faq(d, key), d.id not in reserved, priority.get(d.kind, 2)),
    )
    # The envelope includes the empty brackets. Only later entries need a comma.
    used = len(encoded(body))
    for doc in ordered:
        entry = project(doc, question)
        size = len(encoded(entry))
        total = used + size + int(bool(body["evidence"]))
        if size > MAX_DOCUMENT_BYTES or total > MAX_INPUT_BYTES:
            result.limited = True
            result.dropped_documents = True
            continue
        used = total
        body["evidence"].append(entry)
        result.limited = result.limited or entry["contentLimited"]
        result.document_sources[doc.id] = doc.source.id
        result.source_ids.add(doc.source.id)
        result.rules[doc.id] = {r["ruleId"] for r in entry.get("rules", [])}
        if entry.get("hasDocumentedExample"):
            result.documented_examples.add(doc.id)
        elif entry.get("completeRequestSchemaAvailable"):
            result.example_ids.add(doc.id)
    return result
