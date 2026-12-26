import pytest

from knowledge_assistant.application.services.answer_mapping import map_answer
from knowledge_assistant.application.services.evidence_catalog import intent
from knowledge_assistant.application.services.evidence_ranking import rank_evidence
from knowledge_assistant.infrastructure.planning import evidence_context


def example(demo, kind, name, operation=None, **payload):
    doc = next(d for d in demo.corpus.documents if d.kind == kind).model_copy(deep=True)
    doc.title = doc.id = doc.source.id = name
    doc.operation_id = operation
    doc.payload = payload
    return doc


def ranked(question, docs):
    return rank_evidence(question, docs, intent(question), map_answer(question))


def test_keep_leading_operation_and_reward_links_in_its_scope(demo):
    contract = example(demo, "api_contract", "Lookup", "findAdmin")
    noise = example(demo, "execution", "noise")
    other = example(demo, "scenario", "other", operationIds=["findAdmin"])
    other.source.service = "payments"
    linked = example(demo, "scenario", "linked", operationIds=["findAdmin"])
    docs = [contract, noise, other, linked]
    assert ranked("Is a login recorded?", docs) == [contract, noise, linked, other]
    assert docs == [contract, noise, other, linked]
    assert ranked("Show tests", docs)[0] == noise
    assert ranked("Explain findAdmin", [noise, other, linked, contract])[0] == contract


@pytest.mark.parametrize(
    "q", ["Can I skip the graphics processor?", "Czy można pominąć GPU?", "GPU and CPU constraints"]
)
def test_match_field_in_policy_even_under_parent_dto(demo, q):
    unrelated = example(demo, "scenario", "Empty catalogue")
    policy = example(
        demo,
        "validation",
        "Electronic details",
        normalizedRules=[{"field": "Details", "description": "GPU cannot be null."}],
    )
    assert ranked(q, [unrelated, policy]) == [policy, unrelated]


def test_specific_policy_beats_unrelated_rules_and_respects_budget(demo, monkeypatch):
    docs = [
        example(
            demo, "validation", field, normalizedRules=[{"field": field, "description": "Required"}]
        )
        for field in ("name", "currency")
    ]
    q = "Validation rules for currency"
    ctx = evidence_context.build_context(q, [docs[1]])
    monkeypatch.setattr(
        evidence_context, "MAX_INPUT_BYTES", len(evidence_context.encoded(ctx.body))
    )
    result = evidence_context.build_context(q, docs)
    assert list(result.document_sources) == ["currency"]
    assert result.limited and result.dropped_documents


def test_exact_alias_and_webhook_group_outrank_generic_contract(demo):
    contract = example(demo, "api_contract", "Stripe checkout", "receiveStripeWebhook")
    case = example(
        demo,
        "scenario",
        "Pending",
        operationIds=["receiveStripeWebhook"],
        faqAliases={"arbitrary": "Checkout completed but unpaid"},
    )
    exact = example(
        demo,
        "flow",
        "Payment support",
        faqAliases={"local": "Stripe checkout completed but not paid"},
    )
    for d in [contract, case, exact]:
        d.source.service = "payments"
    q = "Stripe checkout completed but not paid"
    assert ranked(q, [contract, case, exact]) == [exact, case, contract]


def test_alias_count_alone_does_not_overrule_retrieval(demo):
    a = example(demo, "scenario", "first")
    b = example(
        demo,
        "scenario",
        "second",
        faqAliases={str(i): "Login recorded for customer" for i in range(10)},
    )
    assert ranked("Customer login recorded?", [a, b]) == [a, b]
