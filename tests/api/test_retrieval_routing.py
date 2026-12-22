import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.services.evidence_catalog import exact_route
from knowledge_assistant.application.services.evidence_planner import EvidencePlanner
from knowledge_assistant.application.services.knowledge_service import KnowledgeService


@pytest.fixture(autouse=True)
def route_logs(caplog):
    caplog.set_level("INFO", logger="knowledge_assistant.application.services.retrieval_routing")


class NoSearch:
    mode = "azure_hybrid"

    def search(self, *args):
        pytest.fail("A deterministic query must bypass search and embeddings")


class NoModel:
    mode = "model"

    def plan(self, *args):
        pytest.fail("A deterministic query must bypass model planning")


@pytest.mark.parametrize("scope", ["products", "all"])
@pytest.mark.parametrize(
    "question",
    [
        "POST /mobile-phones",
        "POST /mobile-phones, give me response",
        "Pokaż parametry dla POST /mobile-phones",
        "GET /missing",
        "DELETE /mobile-phones",
    ],
)
def test_exact_snapshot_lookup_is_closed_to_fuzzy_results(demo, scope, question, caplog):
    service = KnowledgeService(demo.corpus, NoSearch(), NoModel())
    answer = service.query(Query(service=scope, snapshot_id="demo-v1", question=question))
    assert answer.service == scope
    assert "strategy=exact_lookup" in caplog.text
    if "POST" in question:
        assert answer.sections[0].operation_id == "createMobilePhone"
        assert answer.answer_mode == "evidence"
        assert answer.sources[0].service == "products"
    else:
        assert answer.status == "not_found" and not answer.sources


def test_graph_and_flow_routing_do_not_confuse_inline_routes(demo, caplog):
    answer = KnowledgeService(demo.corpus, NoSearch(), NoModel()).query(
        Query(service="all", snapshot_id="demo-v1", question="Show service dependencies")
    )
    assert answer.retrieval_mode == "dependency_graph"
    assert "strategy=dependency_graph" in caplog.text
    assert not exact_route("Explain what happens if POST /payments/checkout fails")
    assert not exact_route("GET /products and POST /orders")


def test_repeated_hits_do_not_repeat_model_planning(demo, caplog):
    hits = []
    planned = []

    class Search:
        mode = "azure_hybrid"

        def search(self, body, limit):
            hits.append(body.question)
            return [d for d in demo.corpus.documents if d.kind == "flow"]

    class Planner(EvidencePlanner):
        def plan(self, question, documents):
            planned.append(question)
            return super().plan(question, documents)

    service = KnowledgeService(demo.corpus, Search(), Planner())
    body = Query(service="products", snapshot_id="demo-v1", question="Lunar geology")
    assert service.query(body).status == "not_found"
    assert len(set(hits)) == len(hits) == 2 and planned == [body.question]
    assert "reason=no_new_evidence" in caplog.text


def test_missing_validation_only_retried_before_planning(demo):
    calls = []

    class Search:
        mode = "azure_hybrid"

        def search(self, body, limit):
            calls.append(body.question)
            kind = "api_contract" if len(calls) == 1 else "validation"
            return [d for d in demo.corpus.documents if d.kind == kind]

    question = (
        "Explain mobile phone validation and give me the JSON contract to create a mobile phone"
    )
    answer = KnowledgeService(demo.corpus, Search(), EvidencePlanner()).query(
        Query(service="products", snapshot_id="demo-v1", question=question)
    )
    assert len(calls) == 2 and "validation rules" in calls[1]
    assert {s.type for s in answer.sections} == {"api_contract", "validation"}


def test_unknown_service_is_not_retried_and_optional_empty_scope_is_skipped(demo):
    corpus = demo.corpus.model_copy(deep=True)
    doc = corpus.documents[0].model_copy(deep=True)
    doc.id = doc.source.id = "other"
    doc.source.service = "payments"
    corpus.documents.append(doc)
    calls = []

    class Empty:
        mode = "azure_hybrid"

        def search(self, body, limit):
            calls.append(body.service)
            return []

    answer = KnowledgeService(corpus, Empty(), NoModel()).query(
        Query(service="all", snapshot_id="demo-v1", question="Explain Products pricing")
    )
    assert sorted(calls) == ["payments", "products", "products"]
    assert answer.status == "not_found"
    assert not answer.sources


def test_retry_never_truncates_long_constraints(demo):
    calls = []

    class Empty:
        mode = "azure_hybrid"

        def search(self, body, limit):
            calls.append(body.question)
            return []

    question = "Explain ".ljust(3980, "x") + " without retries"
    answer = KnowledgeService(demo.corpus, Empty(), NoModel()).query(
        Query(service="products", snapshot_id="demo-v1", question=question)
    )
    assert answer.status == "not_found" and calls == [question]


def test_exact_route_collision_requires_a_scoped_choice(demo):
    corpus = demo.corpus.model_copy(deep=True)
    doc = next(d.model_copy(deep=True) for d in corpus.documents if d.kind == "api_contract")
    doc.id = doc.source.id = "other"
    doc.source.service = "payments"
    corpus.documents.append(doc)
    service = KnowledgeService(corpus, NoSearch(), NoModel())
    q = Query(service="all", snapshot_id="demo-v1", question="POST /mobile-phones")
    assert len(service.query(q).clarification_options) == 2
    answer = service.query(q.model_copy(update={"operation_source_id": "other"}))
    assert [s.id for s in answer.sources] == ["other"]
