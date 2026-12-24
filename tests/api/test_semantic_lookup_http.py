from fastapi.testclient import TestClient

from knowledge_assistant.api.app import create_app


def test_equivalent_creation_questions_return_same_documented_contract(demo):
    class NoGeneration:
        mode = "model"

        def plan(self, *args):
            raise AssertionError("The documented operation should be resolved without generation")

    with TestClient(create_app(corpus=demo.corpus, planner=NoGeneration())) as client:
        for question in (
            "How can i add new mobile phone?",
            "Jak dodać nowy telefon?",
            "How do I create a handset?",
            "Hey, please how i can creat a mobile phnoe?",
            "Prosze, jak moge dodac nowy telefon?",
            "How add a moblie phone?",
        ):
            response = client.post(
                "/api/v1/query",
                json={"question": question, "service": "products", "snapshotId": "demo-v1"},
            )
            assert response.status_code == 200
            answer = response.json()
            assert answer["answerMode"] == "evidence"
            assert answer["conversation"]["topic"] == question
            contracts = [s for s in answer["sections"] if s["type"] == "api_contract"]
            assert [(s["method"], s["path"]) for s in contracts] == [("POST", "/mobile-phones")]
            assert contracts[0]["sourceIds"] == [
                d.source.id for d in demo.corpus.documents if d.kind == "api_contract"
            ]


def test_snapshot_mapping_resolves_all_services_scope_without_remote_search(demo):
    class NoSearch:
        mode = "azure_hybrid"

        def search(self, *args):
            raise AssertionError("Unexpected remote search")

    with TestClient(create_app(corpus=demo.corpus, retriever=NoSearch())) as client:
        for question in ("Jak moge dodac nowy telefon?", "How can i add new handset?"):
            response = client.post(
                "/api/v1/query",
                json={"question": question, "service": "all", "snapshotId": "demo-v1"},
            )
            assert response.status_code == 200
            answer = response.json()
            assert answer["answerMode"] == "evidence"
            assert answer["conversation"]["topic"] == question
            assert answer["sections"][0]["operationId"] == "createMobilePhone"
            assert {s["service"] for s in answer["sources"]} == {"products"}


def test_multilingual_compound_request_preserves_validation_and_contract(demo):
    corpus = demo.corpus
    policy = next(d for d in corpus.documents if d.kind == "validation")
    policy.payload["operationIds"] = ["createMobilePhone"]
    with TestClient(create_app(corpus=corpus)) as client:
        for question in (
            "create mobile phone, validation, contract (response, request)",
            "Jak dodać nowy telefon, walidacja, kontrakt (odpowiedź, żądanie)?",
        ):
            answer = client.post(
                "/api/v1/query", json=dict(question=question, service="all", snapshotId="demo-v1")
            ).json()
            assert answer["answerMode"] == "evidence"
            assert answer["conversation"]["topic"] == question
            assert [s["type"] for s in answer["sections"]] == ["validation", "api_contract"]
            assert answer["sections"][0]["sourceIds"] == [policy.source.id]


def test_absent_validation_does_not_invent_policy(demo):
    with TestClient(create_app(corpus=demo.corpus)) as client:
        answer = client.post(
            "/api/v1/query",
            json=dict(
                question="add handset, validation, response", service="all", snapshotId="demo-v1"
            ),
        ).json()
        assert answer["status"] == "partial"
        assert [s["type"] for s in answer["sections"]] == ["api_contract"]


def test_ambiguous_semantic_match_requires_valid_source_selection(demo):
    corpus = demo.corpus
    other = next(d for d in corpus.documents if d.kind == "api_contract").model_copy(deep=True)
    other.id = other.source.id = "second"
    other.operation_id = "RegisterMobilePhone"
    other.payload.update(operationId=other.operation_id, path="/devices")
    corpus.documents.append(other)
    with TestClient(create_app(corpus=corpus)) as client:
        query = dict(question="add handset", service="all", snapshotId="demo-v1")
        first = client.post("/api/v1/query", json=query).json()
        assert len(first["clarificationOptions"]) == 2
        query["operationSourceId"] = "unknown"
        assert client.post("/api/v1/query", json=query).status_code == 404
        query["operationSourceId"] = other.source.id
        selected = client.post("/api/v1/query", json=query).json()
        assert selected["sections"][0]["sourceIds"] == [other.source.id]
