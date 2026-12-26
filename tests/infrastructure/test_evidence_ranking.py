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


@pytest.mark.parametrize(
    "q,expected",
    [
        ("Show the request schema", "contract"),
        ("Pokaż odpowiedź JSON", "contract"),
        ("Explain the business process", "flow"),
        ("Pokaż przebieg", "flow"),
        ("What are the validation rules?", "policy"),
        ("Pokaż reguły walidacji", "policy"),
        ("Show BDD scenarios", "case"),
        ("Pokaż scenariusze", "case"),
        ("Show Allure test results", "run"),
        ("Pokaż ostatnie wykonanie", "run"),
    ],
)
def test_prefer_applicable_source_for_requested_claim(demo, q, expected):
    docs = [
        example(demo, "scenario", "case", "readOrder"),
        example(demo, "validation", "published", "readOrder", policyRole="published_only"),
        example(demo, "execution", "no status", "readOrder"),
        example(demo, "flow", "unrelated", "createOrder"),
        example(demo, "api_contract", "wrong operation", "createOrder"),
        example(demo, "api_contract", "contract", "readOrder"),
        example(demo, "flow", "flow", "readOrder"),
        example(demo, "validation", "policy", "readOrder", policyRole="referenced"),
        example(
            demo, "execution", "run", "readOrder", status="failed", scenarioDocumentIds=["case"]
        ),
    ]
    docs[0].payload["executionDocumentIds"] = ["run"]
    result = evidence_context.build_context(q, docs, map_answer(q))
    assert next(iter(result.document_sources)) == expected
    assert set(result.document_sources) == {d.id for d in docs}
    if expected in {"case", "run"}:
        assert set(list(result.document_sources)[:2]) == {"case", "run"}


def test_mixed_intent_preserves_contract_and_policy_before_repeated_contracts(demo):
    q = "Show contract and validation rules"
    docs = [example(demo, "api_contract", f"contract{i}", f"lookup{i}") for i in range(6)]
    policy = example(
        demo, "validation", "policy", operationIds=["lookup0"], policyRole="referenced"
    )
    assert ranked(q, [*docs, policy])[:2] == [docs[0], policy]


@pytest.mark.parametrize("mismatch", ["service", "snapshot", "operation", "one_way", "ambiguous"])
def test_scenario_never_promotes_unverified_run_by_name(demo, mismatch):
    case = example(demo, "scenario", "case", "find", executionDocumentIds=["run"])
    other = example(demo, "scenario", "other", "find")
    run = example(demo, "execution", "run", "find", status="passed", scenarioDocumentIds=["case"])
    if mismatch == "service":
        run.source.service = "invoices"
    elif mismatch == "snapshot":
        run.source.snapshot_id = "other"
    elif mismatch == "operation":
        run.operation_id = "update"
    elif mismatch == "one_way":
        case.payload["executionDocumentIds"] = []
    else:
        run.payload["scenarioDocumentIds"] = ["case", "other"]
    assert ranked("Show BDD scenarios", [case, other, run]) == [case, other, run]


def test_condition_keeps_contract_and_promotes_matching_case_under_byte_limit(demo, monkeypatch):
    op = example(demo, "api_contract", "lookup", "getList")
    unrelated = example(demo, "scenario", "amount 12", "getList", steps=[{"text": "amount 12"}])
    zero = example(demo, "scenario", "amount 0", "getList", steps=[{"text": "amount 0"}])
    q = "Show request for amount = 0"
    mapping = map_answer(q)
    context = evidence_context.build_context(q, [op, zero], mapping)
    monkeypatch.setattr(
        evidence_context, "MAX_INPUT_BYTES", len(evidence_context.encoded(context.body))
    )
    result = evidence_context.build_context(q, [op, unrelated, zero], mapping)
    assert list(result.document_sources) == ["lookup", "amount 0"]
    assert result.limited and result.dropped_documents


def test_exact_alias_beats_source_kind_priority(demo):
    q = "Show validation rules"
    exact = example(demo, "flow", "reviewed", "lookup", faqAliases={"local": q})
    policy = example(demo, "validation", "policy", "lookup", policyRole="referenced")
    assert ranked(q, [policy, exact]) == [exact, policy]


def test_ambiguous_lead_does_not_promote_a_flow_by_guessing_an_operation(demo):
    lead = example(demo, "scenario", "lead", operationIds=["create", "update"])
    flow = example(demo, "flow", "other", "delete")
    candidate = example(demo, "flow", "linked", "update")
    docs = [lead, flow, candidate]
    assert ranked("Show business flow", docs).index(flow) < ranked(
        "Show business flow", docs
    ).index(candidate)


def test_condition_prioritizes_a_reciprocal_run_over_an_unrelated_success(demo):
    contract = example(demo, "api_contract", "get", "lookup")
    unrelated = example(demo, "execution", "amount 12", "lookup", status="passed")
    case = example(demo, "scenario", "amount 0", "lookup", executionDocumentIds=["observed"])
    run = example(
        demo, "execution", "observed", "lookup", status="failed", scenarioDocumentIds=[case.id]
    )
    q = "Show Allure results for amount = 0"
    assert ranked(q, [contract, unrelated, case, run])[:2] == [run, case]
