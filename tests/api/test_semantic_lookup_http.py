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
