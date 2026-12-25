import json
from pathlib import Path

import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.services.context_expansion import expand_context
from knowledge_assistant.application.services.evidence_projection import _compact_table, project
from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.semantic.normalization import normalize_question
from knowledge_assistant.domain.semantic.topics import checkout_topic
from knowledge_assistant.infrastructure.ingestion.faq import FaqCatalog, attach_faq
from knowledge_assistant.infrastructure.planning.evidence_context import build_context


def test_catalogue_and_semantic_variants_agree():
    catalog = FaqCatalog.model_validate_json(Path("knowledge/faq-en.json").read_bytes())
    suite = json.loads(Path("evaluation/semantic-660.json").read_bytes())
    for key, topic in [("PAY-FAQ-04", "tax"), ("PAY-FAQ-05", "state"), ("PAY-FAQ-06", "money")]:
        entry = next(e for e in catalog.entries if e.id == key)
        assert entry.supporting and not entry.alternatives
        assert checkout_topic(entry.question) == topic
        cases = next(g for g in suite if g["id"] == key)
        assert {checkout_topic(normalize_question(q)) for q in cases["questions"].values()} == {
            topic
        }


@pytest.mark.parametrize(
    "question",
    [
        "Stripe webhook charge VAT",
        "compare checkout currency vs direct payment",
        "GET /payments/order/id checkout amount",
        "Stripe session payment status and total",
        "Order status and checkout currency",
        "How much VAT does an invoice show?",
    ],
)
def test_unrelated_or_ambiguous_language_does_not_force_checkout(question):
    assert checkout_topic(question) is None


def test_checkout_bundle_is_scoped_deduplicated_and_bounded(demo):
    corpus = demo.corpus
    for doc in corpus.documents:
        doc.source = doc.source.model_copy(update={"service": "payments"})
    contract = next(d for d in corpus.documents if d.kind == "api_contract")
    contract.operation_id = "createOrderCheckout"
    flow = next(d for d in corpus.documents if d.kind == "flow")
    catalog = FaqCatalog.model_validate(
        dict(
            schemaVersion=1,
            language="en",
            entries=[
                dict(
                    id="PAY-FAQ-01",
                    service="payments",
                    question="What is the VAT charge for this order?",
                    target=dict(kind="api_contract", reference=contract.operation_id),
                    supporting=[dict(kind="flow", reference=flow.title)],
                )
            ],
        )
    )
    attach_faq(corpus, catalog)
    q = Query(
        question="Jak VAT zmienia kwotę zamówienia?",
        service="payments",
        snapshot_id=corpus.snapshot_id,
    )
    assert expand_context([flow, contract], corpus, q, 2) == [contract, flow]
    assert expand_context([], corpus, q, 1) == [contract]
    assert expand_context([], corpus, q.model_copy(update={"service": "products"}), 2) == []
    context = build_context(q.question, [flow, contract])
    assert context.source_ids == {contract.source.id, flow.source.id}
    assert "faqSupportingIds" not in str(context.body)
    flow.source = flow.source.model_copy(update={"snapshot_id": "stale"})
    with pytest.raises(EvidenceVerificationError):
        expand_context([], corpus, q, 2)


def test_projection_preserves_only_documented_checkout_amount_description(demo):
    contract = next(d for d in demo.corpus.documents if d.kind == "api_contract")
    contract.source = contract.source.model_copy(update={"service": "payments"})
    contract.operation_id = "createOrderCheckout"
    desc = "VAT included in the reported amount."
    field = {"description": desc}
    path = (
        "responses 200 content application/json schema properties payment properties amount_minor"
    )
    for key in reversed(path.split()):
        field = {key: field}
    contract.payload["operation"] = field
    assert project(contract)["payment.amount_minor"] == desc
    contract.payload["operation"] = {}
    assert "payment.amount_minor" not in project(contract)


def test_compact_gherkin_preserves_values_and_unknown_metadata():
    cell = {"value": "2.00 PLN"}
    table = {"dataTable": {"rows": [{"cells": [cell]}]}}
    assert json.loads(_compact_table(json.dumps(table))) == {"dataTable": [["2.00 PLN"]]}
    cell["location"] = 123
    assert _compact_table(json.dumps(table)) == json.dumps(table)


def test_checkout_status_with_explicit_values():
    for question in (
        "Can an order in Paid status start checkout?",
        "Can a Created order reserve a Stripe session?",
        "Czy opłacone zamówienie pozwala na rezerwację sesji Stripe?",
        "Czy zamówienie ze statusem Created może przejść do checkoutu?",
    ):
        assert checkout_topic(normalize_question(question)) == "state"
