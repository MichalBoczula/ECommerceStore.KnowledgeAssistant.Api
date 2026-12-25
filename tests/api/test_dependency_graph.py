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


@pytest.mark.parametrize("polish", [True, False])
def test_checkout_synthesis_cites_the_bound_operation_and_direction(polish):
    corpus = corpus_for([(PAY, ORD), (ORD, CAT), (USR, CAT)])
    for doc in corpus.documents:
        doc.payload.update(
            operationId=doc.operation_id,
            mediaType="application/json",
            operation={"responses": {"409": {"description": "Order locked"}}},
        )
        doc.title = "Checkout"
        doc.content = "Checkout"
    with TestClient(create_app(corpus=corpus)) as client:
        question = "Jak działa checkout?" if polish else "Explain checkout"
        response = client.post(
            "/api/v1/query", json={"service": "all", "snapshotId": "v1", "question": question}
        )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "partial"
    first = body["sections"][0]
    assert first["title"] == ("Realizacja zamówienia" if polish else "Checkout overview")
    assert ("kolejności" if polish else "execution order") in first["content"]
    assert "HTTP 409 Order locked" in first["content"]
    assert "GET /products" in first["content"]
    assert {(e["caller"], e["provider"]) for e in body["dependencyEdges"]} == {
        (PAY, ORD),
        (ORD, CAT),
    }
    sources = {s["id"]: s for s in body["sources"]}
    assert set(first["sourceIds"]) == set(sources)
    assert {s["service"] for s in sources.values()} == {PAY, ORD, CAT}
    for edge in body["dependencyEdges"]:
        call, contract = (sources[s] for s in edge["sourceIds"])
        assert call["service"] == edge["caller"] and call["path"].endswith("#L4")
        assert contract["service"] == edge["provider"]


def test_checkout_only_links_operations_supported_by_the_answer():
    corpus = corpus_for([(PAY, ORD), (ORD, CAT)])
    for doc in corpus.documents:
        if doc.source.service == ORD:
            extra = doc.model_copy(deep=True)
            extra.id = extra.source.id = "cart"
            extra.title = extra.content = "Checkout"
            extra.kind = "flow"
            extra.operation_id = None
            corpus.documents.append(extra)
            break
    for doc in corpus.documents:
        if doc.source.service in (CAT, PAY):
            doc.title = doc.content = "Checkout"
    with TestClient(create_app(corpus=corpus)) as client:
        response = client.post(
            "/api/v1/query",
            json={"service": "all", "snapshotId": "v1", "question": "Explain checkout"},
        )
    body = response.json()
    assert body["status"] == "partial"
    assert [(e["caller"], e["provider"]) for e in body["dependencyEdges"]] == [(ORD, CAT)]
    assert "GET /invoices" not in body["sections"][0]["content"]
    assert any("Payments" in item for item in body["limitations"])


@pytest.mark.parametrize(
    "change",
    ["direction", "operation", "path", "citation", "commit", "snapshot", "omitted", "section"],
)
def test_verify_directed_claims_against_pinned_evidence(change):
    from knowledge_assistant.application.contracts import Query
    from knowledge_assistant.application.services.claim_verification import verify_edges
    from knowledge_assistant.application.services.dependency_answers import answer_dependencies

    graph = DependencyGraph(corpus_for([(PAY, ORD), (ORD, CAT)]))
    query = Query(service="all", snapshot_id="v1", question="Who calls Orders?")
    answer = answer_dependencies(query, graph, False)
    assert verify_edges(answer, graph) is answer
    edge = answer.dependency_edges[0]
    if change == "direction":
        edge.caller, edge.provider = edge.provider, edge.caller
    elif change == "operation":
        edge.operation_id = "get-products"
    elif change == "path":
        edge.path = "/payments"
    elif change == "citation":
        edge.source_ids[0] = "unknown"
    elif change == "commit":
        answer.sources[0].commit_sha = "b" * 40
    elif change == "snapshot":
        answer.sources[0].snapshot_id = "old"
    elif change == "omitted":
        edge.source_ids.pop()
    else:
        answer.sections[0].source_ids.append("unknown")
    with pytest.raises(EvidenceVerificationError):
        verify_edges(answer, graph)


@pytest.mark.parametrize("reverse", [True, False])
def test_checkout_conflicting_flow_cites_both_without_asserting_reverse(reverse):
    corpus = corpus_for([(PAY, ORD)])
    for doc in corpus.documents:
        doc.title = doc.content = "Checkout"
    flow = next(d for d in corpus.documents if d.source.service == PAY)
    flow.kind = "flow"
    flow.operation_id = None
    flow.content = "Orders calls Payments" if reverse else "Payments calls Orders"
    with TestClient(create_app(corpus=corpus)) as client:
        response = client.post(
            "/api/v1/query",
            json={"service": "all", "snapshotId": "v1", "question": "Explain checkout"},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "partial"
    assert [(e["caller"], e["provider"]) for e in body["dependencyEdges"]] == [(PAY, ORD)]
    assert "Orders calls Payments" not in response.text
    assert "Payments calls Orders / Invoices" in body["sections"][0]["content"]
    conflicts = [s for s in body["sections"] if s["title"] == "Conflicting sources"]
    assert len(conflicts) == int(reverse)
    if reverse:
        assert set(conflicts[0]["sourceIds"]) == {
            flow.source.id,
            *body["dependencyEdges"][0]["sourceIds"],
        }
        assert "unresolved" in conflicts[0]["content"]


@pytest.mark.parametrize(
    "question,expected",
    [
        (
            "Które usługi wywołuje bezpośrednio Orders przy zakupie telefonu? "
            "Sprawdź Products, Users i Payments bez zgadywania.",
            (ORD, CAT),
        ),
        ("Ktore serwisy wywoluje Orders?", (ORD, CAT)),
        ("Które usługi wywołują Orders?", (PAY, ORD)),
        ("Ktore serwisy wywoluja Orders?", (PAY, ORD)),
        ("Kto wywołuje Orders?", (PAY, ORD)),
        ("Which services use Orders directly?", (PAY, ORD)),
        ("Which services does Orders use directly?", (ORD, CAT)),
        ("Does Orders use Products?", (ORD, CAT)),
        ("Czy Orders korzysta z Products?", (ORD, CAT)),
        ("What calls Orders?", (PAY, ORD)),
        ("What calls does Orders make?", (ORD, CAT)),
        ("Who uses Orders?", (PAY, ORD)),
        ("Orders calls Products. Show the price fields and direct call evidence.", (ORD, CAT)),
    ],
)
def test_dependency_direction(ask, question, expected):
    answer = ask(question)
    assert answer["retrievalMode"] == "dependency_graph"
    assert [(e["caller"], e["provider"]) for e in answer["dependencyEdges"]] == [expected]
