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


@pytest.mark.parametrize(
    ("failure", "tests"),
    [
        ("What happens if it fails?", "Show me those tests"),
        ("A co jeśli to się nie uda?", "Pokaż mi te testy"),
    ],
)
def test_followup_chooses_exact_operation_then_searches_again_for_tests(demo, failure, tests):
    corpus = payments(demo)
    for operation in list(corpus.documents):
        scenario = operation.model_copy(deep=True)
        scenario.id = scenario.source.id = "case-" + operation.id
        scenario.kind = "scenario"
        scenario.title = "Checkout failure " + operation.id
        scenario.content = "The request fails."
        scenario.operation_id = None
        scenario.payload = {"operationIds": [operation.operation_id]}
        corpus.documents.append(scenario)
    flow = corpus.documents[0].model_copy(deep=True)
    flow.id = flow.source.id = "flow"
    flow.operation_id = None
    flow.kind = "flow"
    flow.title = "Checkout"
    flow.content = "Checkout options"
    flow.payload = {"operationIds": ["payOrder", "createOrderCheckout"]}
    corpus.documents.append(flow)
    calls = []

    class Retriever:
        mode = "azure_hybrid"

        def search(self, body, limit):
            calls.append(body.question)
            return [flow] if len(calls) == 1 else corpus.documents[:limit]

    with TestClient(create_app(corpus=corpus, retriever=Retriever())) as client:

        def post(q, **extra):
            return client.post(
                "/api/v1/query",
                json={"service": "all", "snapshotId": "demo-v1", "question": q, **extra},
            )

        first = post("Explain checkout for order AB-03").json()
        context = first["conversation"]
        assert set(context["operationSourceIds"]) == {"payOrder", "createOrderCheckout"}
        ambiguous = post(failure, conversation=context).json()
        assert len(ambiguous["clarificationOptions"]) == 2 and len(calls) == 1
        assert post(failure, conversation=context, operationSourceId="invented").status_code == 404
        assert post(failure, conversation={**context, "snapshotId": "old"}).status_code == 409
        assert (
            post(failure, conversation={**context, "operationSourceIds": ["unknown"]}).status_code
            == 404
        )
        assert len(calls) == 1
        second = post(
            failure, conversation=ambiguous["conversation"], operationSourceId="createOrderCheckout"
        ).json()
        assert "AB-03" in calls[-1] and failure in calls[-1]
        assert second["conversation"]["operationSourceIds"] == ["createOrderCheckout"]
        assert second["service"] == "all"
        third = post(tests, conversation=second["conversation"]).json()
        assert len(calls) == 3
        assert all(
            t in calls[-1] for t in (failure, tests, "AB-03", "POST /payments/{order_id}/checkout")
        )
        assert [s["id"] for s in third["sources"]] == ["case-createOrderCheckout"]
        assert [s["type"] for s in third["sections"]] == ["scenario"]
        assert (
            post("Show me the response", conversation=third["conversation"]).json()["sections"][0][
                "operationId"
            ]
            == "createOrderCheckout"
        )


def test_new_topic_replaces_old_operation_and_does_not_send_old_turns(demo):
    corpus = payments(demo)
    with TestClient(create_app(corpus=corpus)) as client:

        def ask(question, **extra):
            return client.post(
                "/api/v1/query",
                json={
                    "question": question,
                    "snapshotId": "demo-v1",
                    "service": "payments",
                    **extra,
                },
            ).json()

        first = ask("POST /payments/{order_id}/pay, response")
        second = ask(
            "POST /payments/{order_id}/checkout, response", conversation=first["conversation"]
        )
        assert second["conversation"]["operationSourceIds"] == ["createOrderCheckout"]
        assert "/pay," not in second["conversation"]["topic"]
        response = ask("Pokaż odpowiedź JSON", conversation=second["conversation"])
        assert response["sections"][0]["operationId"] == "createOrderCheckout"
        assert (
            ask("Show me those tests", conversation=response["conversation"])["status"]
            == "not_found"
        )


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What happens if it fails?", "declined"),
        ("A co jeśli amount wynosi 0?", "zero"),
        ("Co gdy kwota wynosi zero?", "zero"),
        ("What happens if amount <= 0?", "zero"),
        ("What if amount is less than 1?", "zero"),
    ],
)
def test_followup_tests_keep_the_condition_and_do_not_use_run_status_as_coverage(
    demo, question, expected
):
    corpus = payments(demo)
    for name, title in [
        ("declined", "Card declined"),
        ("zero", "When amount is 0"),
        ("success", "Payment accepted"),
    ]:
        test = corpus.documents[0].model_copy(deep=True)
        test.id = test.source.id = name
        test.title = title
        test.operation_id = None
        test.kind = "execution" if name == "success" else "scenario"
        test.content = title
        test.payload = {
            "operationIds": ["payOrder"],
            "status": "failed" if name == "success" else "passed",
        }
        corpus.documents.append(test)

    class Retriever:
        mode = "azure_hybrid"

        def search(self, body, limit):
            return corpus.documents[:limit]

    service = KnowledgeService(corpus, Retriever(), EvidencePlanner())
    start = Query(
        service="payments",
        question="POST /payments/{order_id}/pay, response",
        snapshot_id="demo-v1",
    )
    first = service.query(start)
    follow = service.query(
        start.model_copy(update={"question": question, "conversation": first.conversation})
    )
    assert follow.conversation.last_question == question
    answer = service.query(
        start.model_copy(
            update={"question": "Show me those tests", "conversation": follow.conversation}
        )
    )
    assert [s.id for s in answer.sources] == [expected]


def test_legacy_demo_resolves_tags_but_does_not_infer_execution_by_title():
    from pathlib import Path

    from knowledge_assistant.domain.models import Corpus

    corpus = Corpus.model_validate_json(Path("examples/demo-corpus.json").read_text())
    with TestClient(create_app(corpus=corpus)) as client:

        def ask(question, **extra):
            return client.post(
                "/api/v1/query",
                json={
                    "service": "products",
                    "snapshotId": "demo-v1",
                    "question": question,
                    **extra,
                },
            ).json()

        first = ask("POST /mobile-phones, response")
        response = ask("Show me the response", conversation=first["conversation"])
        tests = ask("Show me those tests", conversation=response["conversation"])
        assert len(tests["sections"]) == 2
        assert all(
            s["type"] == "scenario" and s["executionStatus"] is None for s in tests["sections"]
        )


def test_multi_tests_recover_only_linked_scoped_scenarios_matching_constraint(demo):
    corpus = payments(demo)
    for name, service, op, content in [
        ("ok", "payments", "payOrder", "amount = 0"),
        ("wrong-value", "payments", "payOrder", "amount = 10"),
        ("other", "products", "payOrder", "amount = 0"),
        ("unrelated", "payments", "refund", "amount = 0"),
    ]:
        d = corpus.documents[0].model_copy(deep=True)
        d.source.id = d.id = name
        d.source.service = service
        d.kind = "scenario"
        d.operation_id = None
        d.content = content
        d.title = name
        d.payload = {"operationIds": [op]}
        corpus.documents.append(d)

    class ContractsOnly:
        mode = "local_keyword"

        def search(self, query, limit):
            return [
                d
                for d in corpus.documents
                if d.kind == "api_contract" and d.source.service == query.service
            ]

    service = KnowledgeService(corpus, ContractsOnly(), EvidencePlanner())
    answer = service.query(
        Query(
            question="Show related tests",
            service="all",
            snapshot_id=corpus.snapshot_id,
            conversation={
                "service": "all",
                "snapshotId": corpus.snapshot_id,
                "topic": "Compare Payments and Products",
                "operationSourceIds": ["payOrder", "createOrderCheckout"],
                "lastQuestion": "What if amount is 0?",
            },
        )
    )
    assert [s.id for s in answer.sources] == ["ok"]


@pytest.mark.parametrize(
    "condition,expected",
    [
        ("What if amount is 0?", {"zero", "run"}),
        ("Co jeśli amount wynosi 0?", {"zero", "run"}),
        ("What if amount is zero?", {"zero", "run"}),
        ("What if amount is below 0?", {"negative"}),
        ("Co gdy kwota <= 0?", {"zero", "negative", "run"}),
    ],
)
def test_scoped_followup_finds_exact_example_and_reciprocal_run_beyond_top_k(
    demo, condition, expected
):
    corpus = payments(demo)
    for name, value in [
        ("zero", "0."),
        ("negative", "-1"),
        ("fraction", "0.25"),
        ("other", "10"),
        ("run", None),
        ("unlinked", None),
    ]:
        d = corpus.documents[0].model_copy(deep=True)
        d.source.id = d.id = d.title = name
        d.source.service = "payments"
        d.kind = "scenario" if value else "execution"
        d.operation_id = None
        d.content = "Recorded"
        d.payload = {"operationIds": ["payOrder"]}
        if value:
            d.payload.update(
                steps=[{"type": "Action", "text": f"request with amount {value}"}],
                executionDocumentIds=["run"],
            )
        else:
            d.payload.update(scenarioDocumentIds=["zero"], status="passed")
        corpus.documents.append(d)

    class ContractsOnly:
        mode = "azure_hybrid"

        def search(self, query, limit):
            return [d for d in corpus.documents if d.source.id == "payOrder"]

    service = KnowledgeService(corpus, ContractsOnly(), EvidencePlanner())
    q = Query(
        question="Show related tests",
        service="payments",
        snapshot_id=corpus.snapshot_id,
        conversation={
            "service": "payments",
            "snapshotId": corpus.snapshot_id,
            "topic": "Payment",
            "operationSourceIds": ["payOrder"],
            "lastQuestion": condition,
        },
    )
    result = service.query(q)
    assert {s.id for s in result.sources} == expected
    assert result.conversation.last_question == condition
    q.conversation.last_question = "What if amount is 777?"
    assert service.query(q).status == "not_found"
