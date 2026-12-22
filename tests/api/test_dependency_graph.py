import pytest
from fastapi.testclient import TestClient

from knowledge_assistant.application.services.dependency_answers import dependency_question
from knowledge_assistant.domain.dependencies import ClientCall, Dependency
from knowledge_assistant.domain.dependency_graph import DependencyGraph
from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.models import Corpus, Document, Source
from knowledge_assistant.main import create_app

PAY = "payments"
ORD = "invoices"
CAT = "products"
USR = "users"


def corpus_for(pairs):
    docs = {}
    for name in (PAY, ORD, CAT, USR):
        src = Source(
            id="s-" + name,
            service=name,
            snapshot_id="v1",
            path=name,
            commit_sha="a" * 40,
            bundle_sha256="b" * 64,
            title=name,
        )
        docs[name] = Document(
            id=name,
            source=src,
            kind="api_contract",
            title=name,
            content=name,
            payload={
                "method": "GET",
                "path": "/" + name,
                "provenance": {"repository": "org/" + name},
            },
            operation_id="get-" + name,
        )
    edges = [
        Dependency(
            caller=a,
            caller_repository="org/" + a,
            caller_revision="a" * 40,
            provider=b,
            provider_repository="org/" + b,
            provider_revision="a" * 40,
            provider_document_id=b,
            provider_source_id="s-" + b,
            method="GET",
            path="/" + b,
            operation_id="get-" + b,
            snapshot_id="v1",
            calls=[ClientCall(path=b + ".py", line=4, sha256="c" * 64)],
        )
        for a, b in pairs
    ]
    return Corpus(
        snapshot_id="v1",
        version="v1",
        manifest_sha256="a" * 64,
        documents=list(docs.values()),
        dependencies=edges,
    )


def test_cycle_depth_shortest_path_and_disconnected_service():
    graph = DependencyGraph(corpus_for([(PAY, ORD), (ORD, CAT), (CAT, PAY)]))
    assert graph.walk(PAY, CAT) == [(PAY, ORD), (ORD, CAT)]
    assert graph.walk(PAY, CAT, max_hops=1) == []
    assert graph.walk(CAT, PAY, reverse=True) == [(PAY, ORD), (ORD, CAT)]
    assert graph.walk(PAY) == [(PAY, ORD), (ORD, CAT), (CAT, PAY)]
    assert graph.walk(PAY, USR) == graph.walk(USR) == graph.walk(PAY, PAY) == []
    assert DependencyGraph(corpus_for([(PAY, CAT), (PAY, ORD), (ORD, CAT)])).walk(PAY, CAT) == [
        (PAY, CAT)
    ]
    with pytest.raises(ValueError):
        graph.walk(PAY, max_hops=4)


@pytest.mark.parametrize(
    "field,value",
    [
        ("snapshot_id", "v2"),
        ("provider_source_id", "other"),
        ("provider_document_id", "other"),
        ("caller_revision", "b" * 40),
        ("provider_revision", "b" * 40),
        ("operation_id", "other"),
    ],
)
def test_reject_stale_binding(field, value):
    corpus = corpus_for([(PAY, ORD)])
    setattr(corpus.dependencies[0], field, value)
    with pytest.raises(EvidenceVerificationError):
        DependencyGraph(corpus)


class NoSearch:
    mode = "azure_hybrid"

    def search(self, *args):
        pytest.fail("Graph queries must not call Azure Search")


@pytest.fixture
def ask():
    with TestClient(
        create_app(corpus=corpus_for([(PAY, ORD), (ORD, CAT)]), retriever=NoSearch())
    ) as client:

        def query(question):
            response = client.post(
                "/api/v1/query", json={"service": "all", "snapshotId": "v1", "question": question}
            )
            assert response.status_code == 200
            return response.json()

        yield query


@pytest.mark.parametrize(
    "question",
    [
        "How does Payments depend on Products?",
        "Jak Payments zależy od Products przez Orders?",
        "Payments → Products",
    ],
)
def test_indirect_path(ask, question):
    answer = ask(question)
    assert answer["status"] == "answered" and answer["retrievalMode"] == "dependency_graph"
    assert [(e["caller"], e["provider"]) for e in answer["dependencyEdges"]] == [
        (PAY, ORD),
        (ORD, CAT),
    ]
    sources = {s["id"]: s for s in answer["sources"]}
    for edge in answer["dependencyEdges"]:
        call, contract = [sources[i] for i in edge["sourceIds"]]
        assert call["url"].endswith(".py#L4") and call["commitSha"] in call["url"]
        assert call["service"] == edge["caller"] and contract["service"] == edge["provider"]
    polish = question.startswith("Jak")
    assert ("kolejności" if polish else "execution order") in answer["limitations"][0]
    assert ("pośrednio" if polish else "indirectly") in answer["sections"][0]["content"]


@pytest.mark.parametrize(
    "question",
    [
        "Does Payments call Products?",
        "Does Orders call Payments?",
        "Does Users depend on Products?",
        "Does Payments depend on Products via Users?",
    ],
)
def test_missing_path_never_fabricates_calls(ask, question):
    answer = ask(question)
    assert answer["status"] == "not_found" and answer["limitations"]
    assert answer["sections"] == answer["sources"] == []


def test_reverse_and_partial(ask):
    assert [e["caller"] for e in ask("Who calls Products?")["dependencyEdges"]] == [ORD]
    assert [
        e["caller"] for e in ask("What is the impact of changing Products?")["dependencyEdges"]
    ] == [ORD, PAY]
    assert ask("Czy Payments zależy od Orders i Users?")["status"] == "partial"


def test_api_lookup_does_not_trigger_graph():
    assert not dependency_question("How do I call GET /orders from Payments?")
    assert not dependency_question("Compare checkout in Orders, Products and Payments")


def test_unknown_service_is_not_an_overview(ask):
    assert ask("Show dependencies for Shipping")["status"] == "not_found"
    assert len(ask("Show dependencies")["dependencyEdges"]) == 2
