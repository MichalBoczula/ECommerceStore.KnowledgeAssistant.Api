import json
from pathlib import Path

import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.planning import AnswerPlan, PlanSection
from knowledge_assistant.application.services.evidence_planner import include_payment_artifact
from knowledge_assistant.application.services.knowledge_service import KnowledgeService
from knowledge_assistant.domain.semantic.normalization import normalize_question
from knowledge_assistant.domain.semantic.payment_focus import payment_focus, payment_topic


def test_payment_topics_are_selective_across_the_whole_suite():
    expected = {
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
