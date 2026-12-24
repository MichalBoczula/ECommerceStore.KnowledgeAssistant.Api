import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.errors import DependencyUnavailableError
from knowledge_assistant.application.services.evidence_planner import EvidencePlanner
from knowledge_assistant.application.services.knowledge_service import KnowledgeService
from knowledge_assistant.domain.errors import (
    EvidenceVerificationError,
    ModelCompletionError,
    ModelFormatError,
    ModelSelectionError,
)
from knowledge_assistant.infrastructure.retrieval.local_retriever import LocalRetriever
from knowledge_assistant.main import create_app

QUESTION = "Compare checkout in Orders, Products and Payments"
SERVICES = ("invoices", "products", "payments")


def corpus_for(demo, services=SERVICES):
    seed = demo.corpus.documents[0]
    docs = []
    for name in services:
        source = seed.source.model_copy(update={"service": name, "id": f"src-{name}"})
        docs.append(
            seed.model_copy(
                update={
                    "id": name,
                    "source": source,
                    "kind": "flow",
                    "title": "Checkout",
                    "content": f"{name} checkout rules",
                    "payload": {},
                    "operation_id": None,
                }
            )
        )
    return demo.corpus.model_copy(update={"documents": docs})


def query(question=QUESTION):
    return Query(question=question, service="all", snapshot_id="demo-v1")


@pytest.mark.parametrize(
    "question", [QUESTION, "Porównaj checkout dla zamówień, produktów i płatności"]
)
def test_scoped_http_request(demo, question):
    corpus = corpus_for(demo)
    with TestClient(create_app(corpus=corpus)) as client:
        body = query(question).model_dump(by_alias=True)
        result = client.post("/api/v1/query", json=body)
        assert result.status_code == 200
        answer = result.json()
        assert answer["service"] == "all" and answer["status"] == "answered"
        assert [s["service"] for s in answer["sources"]] == list(SERVICES)
        assert {s["snapshotId"] for s in answer["sources"]} == {"demo-v1"}
        assert [s["sourceIds"] for s in answer["sections"]] == [[f"src-{n}"] for n in SERVICES]
        assert client.post("/api/v1/query", json={**body, "snapshotId": "old"}).status_code == 409
        single = client.post("/api/v1/query", json={**body, "service": "products"}).json()
        assert single["sections"] == [answer["sections"][1]]


@pytest.mark.parametrize("question", [QUESTION, "Porównaj checkout dla zamówień i produktów"])
def test_missing_orders_snapshot(demo, question):
    corpus = corpus_for(demo, SERVICES[1:])
    service = KnowledgeService(corpus, LocalRetriever(corpus), EvidencePlanner())
    answer = service.query(query(question))
    assert answer.status == "partial"
    assert any("Orders / Invoices is absent" in item for item in answer.limitations)
    assert service.query(query("astronomy")).status == "not_found"


@pytest.mark.parametrize("fault", ["wrong_service", "wrong_snapshot", "corpus", "collision"])
def test_invalid_evidence_fails_whole_request(demo, fault):
    corpus = corpus_for(demo)
    retriever = LocalRetriever(corpus)
    if fault == "corpus":
        corpus.documents[-1].source.snapshot_id = "old"
    elif fault == "collision":
        corpus.documents[-1].source.id = corpus.documents[0].source.id
    else:

        def search(body, limit):
            doc = next(d for d in corpus.documents if d.source.service == body.service)
            if body.service == "payments":
                if fault == "wrong_service":
                    return [corpus.documents[0]]
                source = doc.source.model_copy(update={"snapshot_id": "old"})
                return [doc.model_copy(update={"source": source})]
            return [doc]

        retriever.search = search
    with pytest.raises(EvidenceVerificationError):
        KnowledgeService(corpus, retriever, EvidencePlanner()).query(query())


@pytest.mark.parametrize("failure", ["empty", "unavailable", "outage"])
def test_independent_search_budgets_and_incomplete_results(demo, failure):
    corpus = corpus_for(demo)
    calls = []

    class Retriever:
        mode = "azure_hybrid"

        def search(self, body, limit):
            calls.append((body.service, body.snapshot_id, limit))
            if failure == "outage" or body.service == "payments":
                if failure == "empty":
                    return []
                raise DependencyUnavailableError()
            return LocalRetriever(corpus).search(body, limit)

    service = KnowledgeService(corpus, Retriever(), EvidencePlanner(), max_candidates=3)
    if failure == "outage":
        with pytest.raises(DependencyUnavailableError):
            service.query(query())
        return
    answer = service.query(query())
    expected = [*SERVICES, "payments"] if failure == "empty" else SERVICES
    assert sorted(calls) == sorted((name, "demo-v1", 3) for name in expected)
    assert answer.status == "partial"
    assert any("Payments" in item for item in answer.limitations)
    assert {s.service for s in answer.sources} == {"invoices", "products"}


def test_checkout_without_links_combines_supported_actions_and_flags_direction(demo):
    corpus = corpus_for(demo)
    service = KnowledgeService(corpus, LocalRetriever(corpus), EvidencePlanner())
    answer = service.query(query("Explain checkout"))
    assert answer.status == "partial"
    assert not answer.dependency_edges
    summary = answer.sections[0]
    assert set(summary.source_ids) == {d.source.id for d in corpus.documents}
    assert all(doc.content in summary.content for doc in corpus.documents)
    assert any("direction" in note for note in answer.limitations)
    assert "execution order" in summary.content


def test_checkout_without_evidence_keeps_not_found(demo):
    corpus = corpus_for(demo)
    retriever = LocalRetriever(corpus)
    retriever.search = lambda body, limit: []
    answer = KnowledgeService(corpus, retriever, EvidencePlanner()).query(query("Explain checkout"))
    assert answer.status == "not_found"
    assert not answer.sections and not answer.dependency_edges and not answer.sources


@pytest.mark.parametrize(
    "claim",
    [
        "Orders calls Payments.",
        "Payments is calling Orders without calling SaveChanges.",
        "Products is calling SaveChanges.Payments.",
        "Orders → Payments",
        "Orders wywołuje Payments.",
        "Payments is called by Orders.",
    ],
)
def test_correct_local_citation_cannot_authorize_integration_prose(demo, claim):
    corpus = corpus_for(demo)

    class Planner(EvidencePlanner):
        mode = "model"

        def plan(self, question, documents):
            plan = super().plan(question, documents)
            if documents[0].source.service == "invoices":
                plan.sections[0].text = "The cart contains two items. " + claim
                plan.sections[0].title = claim
                plan.limitations = [claim]
            return plan

    answer = KnowledgeService(corpus, LocalRetriever(corpus), Planner()).query(
        query("Explain checkout")
    )
    assert claim not in answer.model_dump_json()
    assert "The cart contains two items." in answer.sections[0].content
    assert answer.status == "partial" and not answer.dependency_edges
    assert any("withheld" in item for item in answer.limitations)
    assert "products checkout rules" in answer.sections[0].content


@pytest.mark.parametrize("fault", ["unknown", "revision", "content"])
def test_correct_snapshot_label_does_not_authorize_an_unpinned_document(demo, fault):
    corpus = corpus_for(demo)
    retriever = LocalRetriever(corpus)

    def search(body, limit):
        doc = next(d for d in corpus.documents if d.source.service == body.service).model_copy(
            deep=True
        )
        if fault == "unknown":
            doc.source.id = "unknown"
        elif fault == "revision":
            doc.source.commit_sha = "d" * 40
        else:
            doc.content = "Replaced"
        return [doc]

    retriever.search = search
    with pytest.raises(EvidenceVerificationError):
        KnowledgeService(corpus, retriever, EvidencePlanner()).query(query("Explain checkout"))


def test_unknown_citation_is_rejected_even_when_claim_would_be_filtered(demo):
    corpus = corpus_for(demo)

    class Planner(EvidencePlanner):
        def plan(self, question, documents):
            plan = super().plan(question, documents)
            plan.sections[0].text = "Orders calls Payments"
            plan.sections[0].source_ids = ["unknown"]
            return plan

    with pytest.raises(EvidenceVerificationError):
        KnowledgeService(corpus, LocalRetriever(corpus), Planner()).query(query("Explain checkout"))


def test_checkout_followups_refresh_each_service_without_reusing_old_answers(demo):
    corpus = corpus_for(demo)
    scenario = corpus.documents[-1].model_copy(deep=True)
    scenario.id = scenario.source.id = "timeout"
    scenario.kind = "scenario"
    scenario.title = "Checkout timeout"
    scenario.content = "The provider timed out."
    corpus.documents.append(scenario)
    searches = []

    class Retriever:
        mode = "azure_hybrid"

        def search(self, body, limit):
            searches.append((body.service, body.question))
            return [
                d
                for d in corpus.documents
                if d.source.service == body.service
                and (d.kind == "flow" or "those tests" in body.question)
            ]

    service = KnowledgeService(corpus, Retriever(), EvidencePlanner())
    topic = query("Explain checkout for order AB-03")
    first = service.query(topic)
    assert first.conversation.operation_source_ids == []
    failure = service.query(
        query("What happens if it fails?").model_copy(update={"conversation": first.conversation})
    )
    assert all("AB-03" in text and "fails" in text for _, text in searches[3:])
    assert all("failure" in part.question for part in failure.subquestions)
    tests = service.query(
        query("Show me those tests").model_copy(update={"conversation": failure.conversation})
    )
    assert sorted(s for s, _ in searches[6:]) == [
        "invoices",
        "invoices",
        "payments",
        "products",
        "products",
    ]
    assert all(
        "AB-03" in text and "fails" in text and "those tests" in text for _, text in searches[6:]
    )
    assert [s.id for s in tests.sources] == ["timeout"]
    assert [s.type for s in tests.sections] == ["scenario"]


@pytest.mark.parametrize("initial", ["empty", "rejected", "repeat", "stale", "offline"])
def test_only_the_uncovered_step_is_retried_with_original_constraints(demo, initial, caplog):
    corpus = corpus_for(demo)
    unrelated = corpus.documents[-1].model_copy(deep=True)
    unrelated.id = unrelated.source.id = "other"
    unrelated.title = unrelated.content = "unrelated"
    corpus.documents.append(unrelated)
    calls = []
    plans = []

    class Retrieval:
        mode = "azure_hybrid"

        def search(self, body, limit):
            calls.append(body)
            if body.service == "payments":
                if sum(q.service == "payments" for q in calls) == 1:
                    return [] if initial == "empty" else [unrelated]
                if initial == "repeat":
                    return [unrelated.model_copy(deep=True)]
                if initial == "stale":
                    invalid = unrelated.model_copy(deep=True)
                    invalid.source.snapshot_id = "stale"
                    return [invalid]
                if initial == "offline":
                    raise DependencyUnavailableError()
            return [next(d for d in corpus.documents if d.source.service == body.service)]

    class Planner(EvidencePlanner):
        def plan(self, question, documents):
            plans.append(documents[0].id)
            return super().plan(question, documents)

    service = KnowledgeService(corpus, Retrieval(), Planner())
    body = query(QUESTION + " for AB-03")
    if initial == "stale":
        with pytest.raises(EvidenceVerificationError):
            service.query(body)
        return
    answer = service.query(body)
    assert sorted(q.service for q in calls) == sorted([*SERVICES, "payments"])
    pair = [q for q in calls if q.service == "payments"]
    assert pair[0].question != pair[1].question
    assert all(body.question in q.question and q.snapshot_id == body.snapshot_id for q in pair)
    assert plans.count("products") == plans.count("invoices") == 1
    assert "strategy=azure_hybrid" in caplog.text
    assert "strategy=retry service=payments attempt=2" in caplog.text
    assert "AB-03" not in caplog.text
    if initial in {"repeat", "offline"}:
        assert answer.status == "partial"
        assert plans.count("other") == 1
        assert {s.service for s in answer.sources} == {"invoices", "products"}
    else:
        assert answer.status == "answered"
        assert {s.service for s in answer.sources} == set(SERVICES)


@pytest.mark.parametrize(
    ("command", "step", "question"),
    [
        (
            "UpdateMobilePhoneCommand",
            "If information is unchanged, return the existing phone without writing history "
            "or calling SaveChanges.",
            "How does UpdateMobilePhoneCommand handle unchanged information?",
        ),
        (
            "DeleteMobilePhoneCommand",
            "If phone is already inactive, return it without writing history "
            "or calling SaveChanges.",
            "How does DeleteMobilePhoneCommand handle an already inactive phone?",
        ),
    ],
)
def test_product_no_op_steps_remain_local_evidence(demo, command, step, question):
    corpus = corpus_for(demo, ["products"])
    flow = corpus.documents[0]
    flow.title = command
    flow.content = command + "\n" + json.dumps({"steps": [{"label": step}]}, indent=2)
    service = KnowledgeService(corpus, LocalRetriever(corpus), EvidencePlanner())
    answer = service.query(Query(service="products", snapshot_id="demo-v1", question=question))
    assert answer.status == "answered"
    assert step in answer.sections[0].content
    assert answer.sections[0].source_ids == [flow.source.id]
    assert not answer.dependency_edges


@pytest.mark.parametrize("stage", ["search", "answer", "retry"])
@pytest.mark.parametrize("language", ["english", "polish"])
def test_multi20_branch_failure_preserves_only_verified_siblings(demo, caplog, stage, language):
    cases = json.loads(Path("evaluation/semantic-660.json").read_text(encoding="utf-8"))
    text = next(c for c in cases if c["id"] == "MULTI-20")["questions"][language]
    corpus = corpus_for(demo)
    retriever = LocalRetriever(corpus)

    def search(body, limit):
        if body.service == "payments":
            if stage == "search":
                raise KeyError("private upstream body")
            if stage == "retry" and body.question.startswith("payments "):
                raise RuntimeError("private upstream body")
        return [d for d in corpus.documents if d.source.service == body.service]

    retriever.search = search

    class Planner(EvidencePlanner):
        def plan(self, question, documents):
            if documents[0].source.service == "payments":
                if stage == "retry":
                    return super().plan("astronomy", documents)
                raise ModelSelectionError("private upstream body")
            return super().plan("checkout", documents)

    with TestClient(create_app(corpus=corpus, retriever=retriever, planner=Planner())) as client:
        response = client.post("/api/v1/query", json=query(text).model_dump(by_alias=True))
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "partial"
    assert {s["service"] for s in data["sources"]} == {"invoices", "products"}
    assert "src-payments" not in response.text
    assert "private upstream body" not in caplog.text + response.text
    assert any("Payments" in note for note in data["limitations"])
    assert f"request_id={data['requestId']} service=payments stage={stage}" in caplog.text


@pytest.mark.parametrize("failure", [KeyError, RuntimeError])
def test_unexpected_error_without_surviving_evidence_keeps_500(demo, caplog, failure):
    corpus = corpus_for(demo)
    retriever = LocalRetriever(corpus)

    def broken(body, limit):
        raise failure("private text")

    retriever.search = broken
    with TestClient(
        create_app(corpus=corpus, retriever=retriever), raise_server_exceptions=False
    ) as client:
        result = client.post("/api/v1/query", json=query().model_dump(by_alias=True))
    assert result.status_code == 500
    assert f"trace_id={result.json()['traceId']} site={failure.__name__}" in caplog.text
    assert "private text" not in caplog.text + result.text


def failed_variants():
    # KA-24 HTTP 503 inputs. Provider outputs were not recorded. Inject failure
    # at a single service boundary, keeping the original questions verbatim.
    variants = {
        "MULTI-09": ("english", "typo", "technical"),
        "MULTI-10": ("casual", "grammar", "technical"),
        "MULTI-11": ("technical",),
        "MULTI-13": ("english",),
        "MULTI-20": ("polish",),
        "MULTI-25": ("technical",),
        "MULTI-30": ("english", "grammar", "typo", "technical"),
    }
    for case in json.loads(Path("evaluation/semantic-660.json").read_text(encoding="utf-8")):
        for i, variant in enumerate(variants.get(case["id"], ())):
            yield pytest.param(
                case["questions"][variant],
                case["services"],
                (ModelSelectionError, ModelCompletionError, ModelFormatError)[i % 3],
                id=case["id"] + "-" + variant,
            )


@pytest.mark.parametrize("text,services,failure", list(failed_variants()))
def test_ka24_model_failure_in_one_service_only(demo, text, services, failure):
    corpus = corpus_for(demo, ("invoices", "users", "payments", "products"))
    failed = services[0]
    retriever = LocalRetriever(corpus)
    retriever.search = lambda body, limit: [
        d for d in corpus.documents if d.source.service == body.service
    ]

    class Planner(EvidencePlanner):
        def plan(self, question, documents):
            if documents[0].source.service == failed:
                raise failure("private rejected output")
            return super().plan("checkout", documents)

    with TestClient(create_app(corpus=corpus, retriever=retriever, planner=Planner())) as client:
        response = client.post("/api/v1/query", json=query(text).model_dump(by_alias=True))
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "partial"
    cited = {s["service"] for s in data["sources"]}
    assert failed not in cited and cited.intersection(services)
    assert "private rejected output" not in response.text
    assert any("unverified" in note or "zweryfikować" in note for note in data["limitations"])


def test_no_verified_sibling_preserves_verification_error(demo):
    corpus = corpus_for(demo)

    class Planner(EvidencePlanner):
        def plan(self, question, documents):
            if documents[0].source.service == "payments":
                raise ModelFormatError("private")
            return super().plan("astronomy", documents)

    with TestClient(create_app(corpus=corpus, planner=Planner())) as client:
        response = client.post("/api/v1/query", json=query().model_dump(by_alias=True))
    assert response.status_code == 503
    assert response.json()["code"] == "answer_verification_failed"


def test_parallel_replacement_plans_preserve_scope_order(demo, caplog):
    from threading import Barrier

    caplog.set_level("INFO", logger="knowledge_assistant.application.services.service_branch")
    corpus = corpus_for(demo)
    for doc in list(corpus.documents):
        extra = doc.model_copy(deep=True)
        extra.id += "-fresh"
        extra.source.id += "-fresh"
        corpus.documents.append(extra)

    barrier = Barrier(3, timeout=3)

    class Search:
        mode = "azure_hybrid"

        def search(self, body, limit):
            retry = body.question.startswith(body.service + " ")
            return [
                d
                for d in corpus.documents
                if d.source.service == body.service and d.id.endswith("-fresh") == retry
            ]

    class Planner(EvidencePlanner):
        def plan(self, question, documents):
            if not documents[0].id.endswith("-fresh"):
                return super().plan("astronomy", documents)
            barrier.wait()
            return super().plan("checkout", documents)

    answer = KnowledgeService(corpus, Search(), Planner()).query(query())
    assert [s.id for s in answer.sources] == [f"src-{name}-fresh" for name in SERVICES]
    assert caplog.text.count(f"knowledge_branch_timing request_id={answer.request_id}") == 3
    assert QUESTION not in caplog.text


def test_profile_tracks_scopes_and_distinguishes_followup(demo, caplog):
    caplog.set_level("INFO", logger="knowledge_assistant.application.services.profiling")
    with TestClient(create_app(corpus=corpus_for(demo))) as api:
        body = query().model_dump(by_alias=True)
        first = api.post("/api/v1/query", json=body).json()
        second = api.post(
            "/api/v1/query",
            json={**body, "question": "Show those tests", "conversation": first["conversation"]},
        ).json()
    profiles = [
        json.loads(line.split(" ", 1)[1])
        for line in caplog.messages
        if line.startswith("knowledge_profile ")
    ]
    assert [(p["request_id"], p["conversation"]) for p in profiles] == [
        (first["requestId"], False),
        (second["requestId"], True),
    ]
    batches = [
        json.loads(line.split(" ", 1)[1])
        for line in caplog.messages
        if line.startswith("knowledge_stages ")
    ]
    for p in profiles:
        stages = [e for b in batches if b["request_id"] == p["request_id"] for e in b["stages"]]
        assert len(stages) == p["stage_count"]
        assert {e["service"] for e in stages if e["stage"] == "planning"} == set(SERVICES)
        assert p["model_calls"] == p["searches"] == p["provider_ms"] == 0
        assert p["route"] == "cross_service"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Compare Products and Users", {"products", "users"}),
        ("Porównaj Products i Users", {"products", "users"}),
        ("Compare Users and Orders for this mobile phone", {"invoices", "users", "products"}),
        ("Compare Products and Users across all services", {*SERVICES, "users"}),
        ("Porównaj Products i Users we wszystkich serwisach", {*SERVICES, "users"}),
        ("Compare Products and Users end-to-end", {*SERVICES, "users"}),
        ("Explain Products", {*SERVICES, "users"}),
        ("Explain checkout", set(SERVICES)),
    ],
)
def test_query_scope_limits_search_and_model_calls(demo, text, expected):
    corpus = corpus_for(demo, (*SERVICES, "users"))
    searches = []
    plans = []

    class Search:
        mode = "azure_hybrid"

        def search(self, body, limit):
            searches.append(body.service)
            return [d for d in corpus.documents if d.source.service == body.service]

    class Planner(EvidencePlanner):
        def plan(self, question, documents):
            plans.append(documents[0].source.service)
            return super().plan("checkout", documents)

    answer = KnowledgeService(corpus, Search(), Planner()).query(query(text))
    assert sorted(searches) == sorted(plans) == sorted(expected)
    assert {s.service for s in answer.sources} == expected
