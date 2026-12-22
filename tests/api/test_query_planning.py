import pytest
from fastapi.testclient import TestClient

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.services.evidence_planner import EvidencePlanner
from knowledge_assistant.application.services.knowledge_service import KnowledgeService
from knowledge_assistant.application.services.query_planning import (
    SearchTask,
    checkout_flow,
    decompose,
    named_services,
)
from knowledge_assistant.main import create_app


@pytest.mark.parametrize(
    ("question", "failure"),
    [
        (
            "Explain checkout for order AB-03 with 2 items, "
            "Products checks price and Payments creates a session",
            False,
        ),
        (
            "Opisz finalizację zamówienia Z-44 dla 2 sztuk, "
            "Products sprawdza ceny i Payments tworzy sesję",
            False,
        ),
        (
            "What if checkout calls Payments and fails with 504 for order 7b-34 without retries?",
            True,
        ),
        (
            "Co jeśli podczas checkout Payments zwróci 504 "
            "dla zamówienia Z-401 bez ponowienia płatności?",
            True,
        ),
        ("Checkout for order A-1: POST /payments/{order_id}/checkout timed out after 3s", True),
    ],
)
def test_every_service_receives_original_constraints(demo, question, failure):
    searches, plans = {}, {}
    seed = demo.corpus.documents[0]
    docs = []
    for name in ("invoices", "payments", "products", "users"):
        src = seed.source.model_copy(update={"service": name, "id": name})
        docs.append(
            seed.model_copy(
                update={
                    "id": name,
                    "source": src,
                    "title": "Checkout",
                    "content": "Checkout",
                    "payload": {},
                    "kind": "flow",
                    "operation_id": None,
                }
            )
        )
    corpus = demo.corpus.model_copy(update={"documents": docs})

    class Retrieval:
        mode = "azure_hybrid"

        def search(self, body, limit):
            searches[body.service] = body
            return [d for d in docs if d.source.service == body.service]

    class Planner(EvidencePlanner):
        def plan(self, question, documents):
            plans[documents[0].source.service] = question
            return super().plan(question, documents)

    body = Query(service="all", snapshot_id=corpus.snapshot_id, question=question)
    answer = KnowledgeService(corpus, Retrieval(), Planner()).query(body)
    assert set(searches) == set(plans) == {"invoices", "payments", "products"}
    assert len({q.question for q in searches.values()}) == 3
    assert len(answer.subquestions) == 3
    for part in answer.subquestions:
        request = searches[part.service]
        assert request.snapshot_id == body.snapshot_id
        assert question in request.question and question in plans[part.service]
        assert part.question in request.question and part.question in plans[part.service]
        assert ("failure" in part.question or "błędu" in part.question) == failure
    assert body.question == question


def test_clause_ownership_and_long_queries():
    question = "Explain checkout: Products checks SKU-7 and Payments returns HTTP 409"
    q = Query(question=question, service="all", snapshot_id="v1")
    plan = {
        p.service: SearchTask(q, p.service, p.question).scoped_focus()
        for p in decompose(q, named_services(question))
    }
    assert "SKU-7" in plan["products"] and "SKU-7" not in plan["payments"]
    assert "HTTP 409" in plan["payments"]
    long = q.model_copy(update={"question": "checkout ".ljust(3990, "x") + "id=abc-123"})
    task = SearchTask(long, "payments", plan["payments"])
    assert task.retrieval().question == long.question
    assert task.planning_question().endswith(long.question)
    assert not checkout_flow("POST /payments/{order_id}/checkout, give me response")


def payments(demo):
    seed = next(d for d in demo.corpus.documents if d.kind == "api_contract")
    docs = []
    for action, operation in [("pay", "payOrder"), ("checkout", "createOrderCheckout")]:
        path = f"/payments/{{order_id}}/{action}"
        src = seed.source.model_copy(
            update={"id": operation, "service": "payments", "title": operation, "path": path}
        )
        docs.append(
            seed.model_copy(
                update={
                    "id": operation,
                    "source": src,
                    "title": operation,
                    "operation_id": operation,
                    "payload": {
                        "operationId": operation,
                        "method": "POST",
                        "path": path,
                        "mediaType": "application/json",
                        "operation": {"responses": {"200": {"description": operation}}},
                    },
                }
            )
        )
    return demo.corpus.model_copy(update={"documents": docs})


@pytest.mark.parametrize(
    ("question", "prompt"),
    [
        ("Show the payment response", "Which operation"),
        ("Pokaż odpowiedź dla płatności", "O którą operację"),
    ],
)
def test_clarify_then_resolve_only_the_selected_operation(demo, question, prompt):
    corpus = payments(demo)
    with TestClient(create_app(corpus=corpus)) as client:

        def post(**extra):
            return client.post(
                "/api/v1/query",
                json={"service": "all", "snapshotId": "demo-v1", "question": question, **extra},
            )

        first = post().json()
        assert first["status"] == "partial"
        assert prompt in first["sections"][0]["title"]
        assert {o["sourceId"] for o in first["clarificationOptions"]} == {
            s["id"] for s in first["sources"]
        }
        assert len(first["clarificationOptions"]) == 2
        for option in first["clarificationOptions"]:
            answer = post(operationSourceId=option["sourceId"]).json()
            assert answer["service"] == "all"
            assert "clarificationOptions" not in answer
            assert [s["operationId"] for s in answer["sections"]] == [option["operationId"]]
        assert post(operationSourceId="unknown").status_code == 404
        assert post(operationSourceId="payOrder", snapshotId="old").status_code == 409
        assert post(operationSourceId="payOrder", question="unrelated").status_code == 404
        assert "clarificationOptions" not in post(question="Compare both payment contracts").json()
        assert (
            "clarificationOptions"
            not in post(question="POST /payments/{order_id}/pay, response").json()
        )


def test_explicit_checkout_dependency_stays_on_graph():
    assert not checkout_flow("Show checkout dependencies between Payments and Orders")


def test_same_route_with_multiple_methods_requires_an_explicit_operation(demo):
    corpus = payments(demo)
    first, second = corpus.documents
    second.payload.update(path=first.payload["path"], method="GET")
    with TestClient(create_app(corpus=corpus)) as client:
        body = {
            "service": "all",
            "snapshotId": "demo-v1",
            "question": "Response for /payments/{order_id}/pay",
        }
        reply = client.post("/api/v1/query", json=body).json()
        assert {o["method"] for o in reply["clarificationOptions"]} == {"POST", "GET"}
        body["question"] = "GET /payments/{order_id}/pay, response"
        assert "clarificationOptions" not in client.post("/api/v1/query", json=body).json()
