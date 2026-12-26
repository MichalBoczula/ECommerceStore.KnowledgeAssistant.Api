import json
from pathlib import Path

import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.services.context_expansion import expand_context
from knowledge_assistant.application.services.evidence_projection import project
from knowledge_assistant.domain.faq_support import webhook_evidence
from knowledge_assistant.domain.semantic.normalization import normalize_question
from knowledge_assistant.domain.semantic.topics import webhook_topic
from knowledge_assistant.infrastructure.planning.evidence_context import build_context


def test_payment_variants_preserve_other_intents():
    expected = {
        "PAY-FAQ-13": "signature",
        "PAY-FAQ-14": "unpaid",
        "PAY-FAQ-15": "async_success",
        "PAY-FAQ-18": "browser",
    }
    suite = json.loads(Path("evaluation/semantic-660.json").read_bytes())
    for item in suite:
        if item["id"].startswith("PAY-FAQ-"):
            for question in item["questions"].values():
                assert webhook_topic(normalize_question(question)) == expected.get(item["id"]), (
                    question
                )


@pytest.mark.parametrize(
    "question",
    [
        "What Stripe checkout URL should I redirect payment to?",
        "Compare Stripe delayed payment success vs failed payment",
        "Stripe delayed payment failed",
        "Is expired checkout complete but unpaid?",
        "What if the webhook has a bad signature and checkout completed unpaid?",
        "GET /payments/checkout completed unpaid",
        "Refund after successful asynchronous payment on Stripe",
        "Can I change my signature?",
    ],
)
def test_no_forced_event(question):
    assert webhook_topic(question) is None


def test_payment_event_evidence_is_unique_scoped_and_bounded(demo):
    corpus = demo.corpus
    contract = next(d for d in corpus.documents if d.kind == "api_contract")
    case = next(d for d in corpus.documents if d.kind == "scenario")
    for d in [contract, case]:
        d.source = d.source.model_copy(update={"service": "payments"})
    contract.operation_id = "receiveStripeWebhook"
    question = "Stripe checkout completed but not yet paid"
    case.payload.update(
        operationIds=[contract.operation_id], faqAliases={"local": question}, scenarioIds=["event"]
    )
    query = Query(question=question, service="payments", snapshot_id=corpus.snapshot_id)
    assert expand_context([contract, case], corpus, query, 2) == [case, contract]
    assert expand_context([], corpus, query, 1) == [case]
    assert build_context(question, [contract, case]).source_ids == {
        contract.source.id,
        case.source.id,
    }
    contract.payload["faqAliases"] = {"second": question}
    assert webhook_evidence(question, [contract, case]) == []
    case.payload["faqAliases"] = {}
    ref = {"coverage": "related", "scenarioId": "event"}
    contract.payload["faqAllureExamples"] = {"second": [ref]}
    assert webhook_evidence(question, [contract, case]) == [contract]
    ref["coverage"] = "direct"
    assert webhook_evidence(question, [contract, case]) == [contract, case]
    assert webhook_evidence(question, [contract]) == [contract]
    for change in ({"service": "users"}, {"snapshot_id": "stale"}):
        other = case.model_copy(update={"source": case.source.model_copy(update=change)})
        assert webhook_evidence(question, [contract, other]) == [contract]


def test_webhook_projection_bounds_documented_signature(demo):
    doc = next(d for d in demo.corpus.documents if d.kind == "api_contract")
    doc.source = doc.source.model_copy(update={"service": "payments"})
    doc.operation_id = "receiveStripeWebhook"
    doc.payload["operation"] = {
        "description": "Check the signed body.",
        "parameters": [
            {"in": "header", "name": "Stripe-Signature", "description": "ą" * 300},
            {"in": "header", "name": "other", "description": "irrelevant"},
        ],
    }
    projected = project(doc)
    assert projected["operationDescription"] == "Check the signed body."
    assert projected["parameterDescriptions"] == {"Stripe-Signature": "ą" * 256}
    assert projected["contentLimited"]


def test_webhook_alternative_matches_question_and_condition(demo):
    contract = next(d for d in demo.corpus.documents if d.kind == "api_contract")
    case = next(d for d in demo.corpus.documents if d.kind == "scenario")
    for doc in (contract, case):
        doc.source.service = "payments"
    contract.operation_id = "receiveStripeWebhook"
    contract.payload["faqAliases"] = {
        "signature": "What if a Stripe webhook has an invalid signature?"
    }
    contract.payload["faqAlternativeIds"] = {"signature": [case.id]}
    case.title = "Reject a signature from another endpoint secret"
    case.payload = {"operationIds": [contract.operation_id]}
    question = "Stripe webhook with a bad signature"
    assert webhook_evidence(question, [contract, case]) == [contract, case]
    assert webhook_evidence("Stripe webhook with a missing signature", [contract, case]) == [
        contract
    ]
    assert webhook_evidence(question, [contract]) == [contract]
    case.source.snapshot_id = "stale"
    assert webhook_evidence(question, [contract, case]) == [contract]
