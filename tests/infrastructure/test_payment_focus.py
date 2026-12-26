import json
from pathlib import Path

import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.planning import AnswerPlan, PlanSection
from knowledge_assistant.application.services.answer_assembler import assemble
from knowledge_assistant.application.services.claim_verification import review_local
from knowledge_assistant.application.services.evidence_planner import include_payment_artifact
from knowledge_assistant.application.services.evidence_projection import project
from knowledge_assistant.application.services.knowledge_service import KnowledgeService
from knowledge_assistant.application.services.payment_outcomes import (
    expected_outcomes,
    payment_summary,
)
from knowledge_assistant.domain.semantic.normalization import normalize_question
from knowledge_assistant.domain.semantic.payment_focus import (
    payment_focus,
    payment_support,
    payment_topic,
)


def test_payment_topics_are_selective_across_the_whole_suite():
    expected = {
        "PAY-FAQ-08": "timeout",
        "PAY-FAQ-17": "expiration",
        "PAY-FAQ-20": "invoice_recovery",
        "PAY-FAQ-05": "eligibility",
        "PAY-FAQ-07": "reuse",
        "PAY-FAQ-11": "missing",
        "PAY-FAQ-18": "browser",
        "PAY-FAQ-19": "fulfillment",
    }
    for group in json.loads(Path("evaluation/semantic-660.json").read_bytes()):
        if group["id"].startswith("PAY-FAQ-"):
            for question in group["questions"].values():
                assert payment_topic(normalize_question(question)) == expected.get(group["id"]), (
                    question
                )


@pytest.mark.parametrize(
    "question",
    [
        "Recover the same checkout session on retry after provider timeout",
        "Can a successful Stripe payment mark an order paid if invoice creation fails?",
        "Stripe success paid order invoice PDF recovery",
        "Can I read order payment without an order ID?",
        "Does the Stripe redirect URL contain the payment state?",
        "GET /payments read missing order payment",
        "Compare a second checkout to a new session",
        "Can checkout reuse the same session twice? What if it expires?",
        "Czy sam powrót ze Stripe zmienia stan płatności po błędzie faktury?",
    ],
)
def test_mixed_and_negative_cases(question):
    assert payment_topic(question) is None


@pytest.fixture
def payments(demo):
    corpus = demo.corpus
    for doc in corpus.documents:
        doc.source = doc.source.model_copy(update={"service": "payments"})
    contract = next(d for d in corpus.documents if d.kind == "api_contract")
    case = next(d for d in corpus.documents if d.kind == "scenario")
    contract.operation_id = "createOrderCheckout"
    case.payload.update(
        operationIds=[contract.operation_id], faqAliases={"local": "Can I call checkout twice?"}
    )
    return corpus, contract, case


def test_requires_unique_reviewed_case_and_matching_pinned_operation(payments):
    corpus, contract, case = payments

    def resolve(*docs):
        return payment_focus(
            "Czy ponownie użyję tę samą sesję Stripe?", list(docs), corpus.snapshot_id
        )

    assert resolve(contract, case) == case
    assert resolve(case) is None
    assert resolve(contract, contract, case) is None
    assert resolve(contract, case, case) is None
    for change in ({"service": "users"}, {"snapshot_id": "stale"}):
        assert (
            resolve(
                contract, case.model_copy(update={"source": case.source.model_copy(update=change)})
            )
            is None
        )
    case.payload["operationIds"] = ["payOrder"]
    assert resolve(contract, case) is None


def explanation(doc):
    return AnswerPlan(
        status="partial",
        limitations=["Only a definition."],
        sections=[
            PlanSection(
                type="explanation",
                title="Checkout",
                text="Checkout is documented.",
                source_ids=[doc.source.id],
                rule_ids=[],
                document_id=None,
                generated_example_json=None,
            )
        ],
    )


def test_scoped_question_restores_missing_scenario_without_reciting_model_claims(payments):
    corpus, contract, case = payments

    class Search:
        mode = "local_keyword"

        def search(self, body, limit):
            return [contract]

    class Planner:
        mode = "model"

        def plan(self, question, documents):
            assert case in documents
            return explanation(contract)

    answer = KnowledgeService(corpus, Search(), Planner()).query(
        Query(
            service="payments",
            snapshot_id=corpus.snapshot_id,
            question="Can I recover the same Stripe session on checkout retry?",
        )
    )
    assert answer.status == "partial"
    assert answer.limitations[0] == "Only a definition."
    sections = {s.type: s for s in answer.sections}
    assert sections["scenario"].source_ids == [case.source.id]
    assert sections["explanation"].source_ids == [contract.source.id]


def test_artifact_is_bounded_and_never_promotes_a_refusal(payments):
    _, contract, case = payments
    plan = explanation(case)
    added = include_payment_artifact(plan, contract)
    assert added.sections[-1].type == "api_contract"
    assert added.sections[-1].document_id == contract.id
    assert include_payment_artifact(added, contract) == added
    assert include_payment_artifact(plan, case) == plan
    full = plan.model_copy(update={"sections": plan.sections * 12})
    assert include_payment_artifact(full, contract) == full
    refusal = AnswerPlan(status="not_found", sections=[], limitations=[])
    assert include_payment_artifact(refusal, contract) == refusal


@pytest.mark.parametrize(
    "question",
    [
        "Stripe checkout timeout after the provider accepted the request",
        "Retry the failed Paid update after invoice creation",
        "Did my Stripe session expire or did checkout time out?",
        "Why did the login session expire?",
        "Can a failed invoice be retried before Paid?",
        "Retry webhook after Stripe checkout timeout",
        "How do I handle a Stripe checkout timeout? Can I refund?",
    ],
)
def test_failure_stages_do_not_collapse(question):
    assert payment_topic(question) is None


def outcome(*rows):
    return {
        "type": "Outcome",
        "text": "the complete durable fulfillment record is",
        "argument": {
            "dataTable": {
                "rows": [
                    {"cells": [{"value": v} for v in row]} for row in [("Field", "Value"), *rows]
                ]
            }
        },
    }


def test_ordered_outcomes_exclude_fixtures_and_untrusted_fields(payments):
    _, _, case = payments
    case.payload["steps"] = [
        {**outcome(("LogicalInvoices", "3")), "type": "Context"},
        outcome(
            ("fulfillment_status", '"retry"'),
            ("payment.status", "pending calls Orders"),
            ("order_id", "42"),
        ),
        outcome(("fulfillment_status", "completed"), ("LogicalInvoices", "1")),
    ]
    assert project(case)["expectedOutcomesInOrder"] == [
        {"fulfillment_status": "retry"},
        {"fulfillment_status": "completed", "LogicalInvoices": "1"},
    ]
    case.payload["steps"] = [outcome(("LogicalInvoices", "1"), ("LogicalInvoices", "2"))]
    assert expected_outcomes(case) == []
    case.payload["steps"] = [{"type": "Outcome", "argument": {"dataTable": None}}]
    assert expected_outcomes(case) == []


def test_worker_flow_is_not_an_http_dependency(payments):
    corpus, contract, case = payments
    q = "What does the fulfillment worker do after a verified payment succeeds?"
    case.payload.update(operationIds=["receiveStripeWebhook"], faqAliases={"local": q})
    contract.operation_id = "receiveStripeWebhook"
    flow = next(d for d in corpus.documents if d.kind == "flow")
    flow.operation_id = None
    flow.payload["value"] = {"kind": "command", "id": "payments.flow.fulfill", "effects": "Batch"}
    assert payment_support(q, case, [case, flow, contract]) == [flow]
    assert project(flow)["declaredFlow"] == {"kind": "command", "effects": "Batch"}
    assert payment_support(q, case, [case, flow, flow]) == []
    flow.operation_id = contract.operation_id
    assert payment_support(q, case, [case, flow]) == []


def test_timeout_binds_only_reviewed_same_scope_alternative(payments):
    _, contract, case = payments
    q = "Stripe checkout creation timeout"
    other = case.model_copy(deep=True, update={"id": "alternate"})
    case.payload.update(faqAliases={"local": q}, faqAlternativeIds={"local": [other.id]})
    assert payment_support(q, case, [case, contract, other]) == [other, contract]
    other.source.snapshot_id = "stale"
    assert payment_support(q, case, [case, contract, other]) == [contract]
    other.source.snapshot_id = case.source.snapshot_id
    other.payload["operationIds"] = ["payOrder"]
    assert payment_support(q, case, [case, contract, other]) == [contract]


def test_filtered_prose_can_only_recover_cited_local_expectations(payments):
    corpus, contract, case = payments
    q = "Can I call checkout twice?"
    case.payload["steps"] = [outcome(("payment.status", "pending"))]
    query = Query(question=q, service="payments", snapshot_id=corpus.snapshot_id)
    plan = explanation(case)
    plan.status = "answered"
    plan.sections[0].text = "Payments calls Invoices."

    def review(docs):
        answer = assemble(query, [contract, case], plan, "model", "local_keyword", True)
        return review_local(answer, docs, q)

    result = review([case, contract])
    assert result.status == "partial" and not result.dependency_edges
    assert "Expected BDD outcomes" in result.sections[0].content
    assert "pending" in result.sections[0].content
    assert "Invoices" not in result.sections[0].content
    assert result.sections[0].source_ids == [case.source.id]
    assert "withheld" in result.limitations[-1]
    assert "withheld" in review([contract]).sections[0].content
    stale = case.model_copy(deep=True)
    stale.source.snapshot_id = "stale"
    assert "withheld" in review([stale]).sections[0].content
    plan.sections[0].text = "Payment is pending. Payments calls Invoices."
    assert review([case]).sections[0].content == "Payment is pending."


def test_webhook_route_requires_matching_contract(payments):
    _, contract, _ = payments
    q = "Gdzie trafia webhook Stripe?"
    contract.operation_id = "receiveStripeWebhook"
    contract.payload.update(method="POST", path="/payments/webhooks/stripe")
    assert payment_summary(q, [contract], True) == "OpenAPI — POST /payments/webhooks/stripe."
    assert not payment_summary(q, [contract, contract], True)
    contract.payload["path"] = "/payments/stripe calls Orders"
    assert not payment_summary(q, [contract], True)
