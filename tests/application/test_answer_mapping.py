import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.services.answer_mapping import Profile, map_answer
from knowledge_assistant.application.services.structured_query import build_query_plan
from knowledge_assistant.domain.semantic.operations import OperationMap


@pytest.mark.parametrize(
    ("question", "profile"),
    [
        ("How can I add a mobile phone?", Profile.OPERATION),
        ("Pokaż kontrakt dla klienta", Profile.OPERATION),
        ("Opisz proces biznesowy rejestracji klienta", Profile.FLOW),
        ("Explain the business flow for billing", Profile.FLOW),
        ("Show validation rules and the request contract", Profile.VALIDATION),
        ("Jakie są reguły walidacji telefonu?", Profile.VALIDATION),
        ("Compare Orders, Payments and Products", Profile.CROSS_SERVICE),
        ("Porównaj zamówienia i płatności", Profile.CROSS_SERVICE),
        ("What can go wrong during checkout?", Profile.FAILURE),
        ("Co jeśli płatność się nie powiedzie?", Profile.FAILURE),
        ("Show BDD scenarios and Allure executions for failed payments", Profile.TESTS),
        ("Pokaż wyniki testów walidacji", Profile.TESTS),
    ],
)
def test_profiles_use_the_original_plan(demo, question, profile):
    query = Query(question=question, service="all", snapshot_id=demo.corpus.snapshot_id)
    plan = build_query_plan(query, demo.corpus, OperationMap(demo.corpus))
    mapping = map_answer(question, plan)
    assert mapping.profile == profile
    assert mapping.sections == plan.sections


def test_cross_service_failure_keeps_both_directions_of_guidance(demo):
    q = Query(
        question="If payment fails, can we issue an invoice?",
        service="all",
        snapshot_id=demo.corpus.snapshot_id,
    )
    plan = build_query_plan(q, demo.corpus, OperationMap(demo.corpus))
    assert plan.route == "investigate"
    mapping = map_answer(q.question, plan)
    assert mapping.profile == Profile.FAILURE
    assert mapping.cross_service
