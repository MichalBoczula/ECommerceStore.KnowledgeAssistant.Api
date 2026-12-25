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


@pytest.mark.parametrize(
    "question",
    [
        "When Products changes the price after a cart is saved, "
        "what amount do Orders and Payments use?",
        "Cart saved Products price change Orders Payments use what amount?",
        "What do Orders and Payments use to calculate the amount?",
        "Do Products and Users use a single SQL transaction?",
        "Czy Orders korzysta z ceny zapisanej w Products?",
        "Jak sprawdzić w Payments i Invoices, czy zamówienie ma PDF? Podaj metody i ścieżki.",
        "From browsing Products phones to an Orders cart, what calls and fields do I need?",
        "Payments Invoices two calls same order same time what happen?",
    ],
)
def test_business_and_api_questions_keep_cross_service_evidence(demo, question):
    plan = build(demo.corpus, question)
    assert plan.route in {"investigate", "cross_service"}
    assert len(plan.required) >= 2


def test_polish_save_keeps_both_writes(demo):
    plan = build(demo.corpus, "Czy mogę zapisać telefon za zero złotych?", "products")
    assert plan.actions == {"create", "update"}
    assert not plan.candidates
