import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.services.structured_query import build_query_plan
from knowledge_assistant.domain.semantic.operations import OperationMap


def build(corpus, text, service="all"):
    query = Query(question=text, service=service, snapshot_id=corpus.snapshot_id)
    return build_query_plan(query, corpus, OperationMap(corpus))


def test_plan_keeps_all_topics_and_pinned_source(demo):
    plan = build(demo.corpus, "create mobile phone, validation, contract (response, request)")
    assert plan.route == "operation"
    assert plan.actions == {"create"}
    assert plan.entities == {("products", "mobile_phone")}
    assert plan.sections == ("validation", "contract", "response", "request")
    assert plan.candidate_source_ids == tuple(
        d.source.id for d in demo.corpus.documents if d.kind == "api_contract"
    )
    assert not plan.ambiguous


@pytest.mark.parametrize(
    "question",
    [
        "create handset, validation, then pay",
        "save phone",
        "create phone, response for order",
        "create phone, BDD and Allure",
    ],
)
def test_qualified_or_ambiguous_commands_do_not_force_one_operation(demo, question):
    plan = build(demo.corpus, question, "products")
    assert plan.route == "scoped"
    assert not plan.candidates


@pytest.mark.parametrize(
    "question,route,required",
    [
        (
            "How do Products and Payments handle checkout?",
            "cross_service",
            {"products", "payments", "invoices"},
        ),
        (
            "Does Orders depend on Products and Payments? Show dependencies",
            "dependencies",
            {"invoices", "products", "payments"},
        ),
        ("If payment fails, can we issue an invoice?", "investigate", {"payments", "invoices"}),
    ],
)
def test_required_services_survive_missing_snapshot_data(demo, question, route, required):
    plan = build(demo.corpus, question)
    assert plan.route == route
    assert plan.required == required
    assert set(plan.services) <= {"products"}
    if route != "dependencies":
        assert {q.service for q in plan.questions} == required


def test_exact_route_wins_over_semantic_actions(demo):
    plan = build(demo.corpus, "GET /mobile-phones, response")
    assert plan.route == "exact"
    assert not plan.candidate_source_ids
