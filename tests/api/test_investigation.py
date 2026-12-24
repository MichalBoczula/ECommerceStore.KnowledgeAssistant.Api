import json

import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.errors import DependencyUnavailableError
from knowledge_assistant.application.services import investigation
from knowledge_assistant.application.services.evidence_planner import EvidencePlanner
from knowledge_assistant.application.services.knowledge_service import KnowledgeService
from knowledge_assistant.application.services.query_planning import investigation_questions
from knowledge_assistant.domain.errors import EvidenceVerificationError

QUESTION = "Can an invoice be issued if payment fails for order AB-03?"
POLISH = "Czy po nieudanej płatności można wystawić fakturę?"


def query(question=QUESTION, service="all"):
    return Query(question=question, service=service, snapshot_id="demo-v1")


class Search:
    mode = "azure_hybrid"

    def __init__(self, corpus):
        seed = corpus.documents[0]
        self.calls = []
        self.docs = {}
        for key, service, title, text in [
            ("failure", "payments", "Payment", "A declined payment leaves the order unpaid."),
            ("general", "invoices", "Invoice", "Invoices have a number and payment reference."),
            ("rule", "invoices", "Invoice", "An invoice requires a paid order."),
        ]:
            source = seed.source.model_copy(update={"service": service, "id": "src-" + key})
            self.docs[key] = seed.model_copy(
                update=dict(
                    id=key,
                    source=source,
                    kind="flow",
                    title=title,
                    content=text,
                    payload={},
                    operation_id=None,
                )
            )
        self.corpus = corpus.model_copy(update={"documents": list(self.docs.values())})
        self.retry = "rule"

    def search(self, body, limit):
        self.calls.append(body)
        if body.service == "payments":
            return [self.docs["failure"]]
        if self.retry == "offline":
            raise DependencyUnavailableError()
        if sum(q.service == "invoices" for q in self.calls) == 1:
            return [self.docs["general"]]
        return [self.docs[self.retry]]


@pytest.fixture
def service(demo, caplog):
    caplog.set_level("INFO", logger=investigation.__name__)
    search = Search(demo.corpus)
    return KnowledgeService(search.corpus, search, EvidencePlanner())


def trace(caplog):
    [record] = [r.getMessage() for r in caplog.records if r.name == investigation.__name__]
    return json.loads(record.removeprefix("knowledge_investigation "))


def test_selective_invoice_retry(service, caplog):
    answer = service.query(query())
    calls = service.retriever.calls
    assert {q.service for q in calls[:2]} == {"payments", "invoices"}
    assert len(calls) == 3 and calls[-1].service == "invoices"
    assert all(QUESTION in q.question and q.snapshot_id == "demo-v1" for q in calls)
    assert "invoice eligibility" in calls[-1].question
    log = trace(caplog)
    assert log["request_id"] == answer.request_id and "AB-03" not in str(log)
    assert log["questions"] == {q.service: q.question for q in answer.subquestions}
    assert [e["step"] for e in log["events"]] == [
        "retrieve",
        "retrieve",
        "assess",
        "retry",
        "assess",
        "answer",
        "answer",
    ]
    assert log["events"][2]["gaps"] == {"invoices": "invoice_eligibility"}
    assert log["events"][3]["evidence_ids"] == ["rule"]
    assert log["remaining_tools"] == 5 and log["remaining_rounds"] == 0 and not log["gaps"]
    assert {"src-failure", "src-rule"} <= {s.id for s in answer.sources}
    assert answer.status == "partial"
    assert (
        "paid order" in answer.sections[0].content
        and "declined payment" in answer.sections[0].content
    )


@pytest.mark.parametrize("retry", ["general", "offline"])
def test_unresolved_gap(service, caplog, retry):
    service.retriever.retry = retry
    answer = service.query(query())
    assert answer.status == "partial"
    assert any("eligibility" in item for item in answer.limitations)
    assert trace(caplog)["gaps"] == {
        "invoices": "unavailable" if retry == "offline" else "invoice_eligibility"
    }
    assert len(service.retriever.calls) <= 3


def test_polish(service, caplog):
    service.retriever.retry = "general"
    answer = service.query(query(POLISH))
    assert "faktura" in trace(caplog)["questions"]["invoices"]
    assert any("warunków wystawienia" in s for s in answer.limitations)


def test_wrong_scope_on_retry(service):
    service.retriever.retry = "failure"
    with pytest.raises(EvidenceVerificationError):
        service.query(query())


@pytest.mark.parametrize(
    ("kwargs", "count", "left"), [({"rounds": 1}, 2, 6), ({"tools": 2}, 1, 0), ({"tools": 4}, 2, 0)]
)
def test_budget(service, caplog, kwargs, count, left):
    body = query()
    answer = investigation.investigate(
        body,
        investigation_questions(body),
        {"payments", "invoices"},
        service._retrieve,
        service._answer,
        "azure_hybrid",
        True,
        12,
        service.graph,
        **kwargs,
    )
    assert len(service.retriever.calls) == count
    assert trace(caplog)["remaining_tools"] == left
    assert answer.status == "partial" and "invoices" in trace(caplog)["gaps"]


@pytest.mark.parametrize(
    ("question", "scope"),
    [
        ("POST /mobile-phones", "all"),
        ("Show service dependencies", "all"),
        ("Explain checkout", "all"),
        (QUESTION, "products"),
    ],
)
def test_bypass(demo, monkeypatch, question, scope):
    from knowledge_assistant.infrastructure.retrieval.local_retriever import LocalRetriever

    monkeypatch.setattr(
        investigation, "investigate", lambda *a, **kw: pytest.fail("Unexpected graph")
    )
    KnowledgeService(demo.corpus, LocalRetriever(demo.corpus), EvidencePlanner()).query(
        query(question, scope)
    )


def test_complete_evidence_stops_after_first_round(service, caplog):
    service.retriever.docs["general"] = service.retriever.docs["rule"]
    service.query(query())
    log = trace(caplog)
    assert log["remaining_rounds"] == 1 and log["remaining_tools"] == 6
    assert not log["gaps"] and len(service.retriever.calls) == 2


def test_empty_snapshot_scope(service, caplog):
    service.corpus = service.corpus.model_copy(
        update={"documents": [service.retriever.docs["failure"]]}
    )
    answer = service.query(query())
    assert answer.status == "partial"
    assert trace(caplog)["gaps"] == {"invoices": "absent"}
    assert [q.service for q in service.retriever.calls] == ["payments"]


def test_investigation_discards_unverified_payment_answer(service, caplog):
    from knowledge_assistant.domain.errors import ModelFormatError

    original = service.planner.plan

    def plan(question, documents):
        if documents[0].source.service == "payments":
            raise ModelFormatError("private")
        return original(question, documents)

    service.planner.plan = plan
    answer = service.query(query())
    assert answer.status == "partial"
    assert {s.service for s in answer.sources} == {"invoices"}
    assert trace(caplog)["gaps"]["payments"] == "unavailable"
    assert any("unverified" in note for note in answer.limitations)


def test_parallel_investigation_keeps_order_and_tool_reservations(service, caplog):
    from threading import Barrier

    retrieval = Barrier(2, timeout=3)
    planning = Barrier(2, timeout=3)
    original = service.retriever.search

    def search(body, limit):
        if "invoice eligibility" not in body.question:
            retrieval.wait()
        return original(body, limit)

    class Planner(EvidencePlanner):
        def plan(self, question, documents):
            planning.wait()
            return super().plan(question, documents)

    service.retriever.search = search
    api = KnowledgeService(service.corpus, service.retriever, Planner())
    answer = api.query(query())
    log = trace(caplog)
    assert log["remaining_tools"] == 5
    assert [e["service"] for e in log["events"] if e["step"] == "answer"] == [
        "payments",
        "invoices",
    ]
    assert {"src-failure", "src-rule"} <= {s.id for s in answer.sources}


def test_profile_joins_langgraph_retries_and_answers(service, caplog):
    from knowledge_assistant.application.services import profiling as perf

    caplog.set_level("INFO", logger=perf.__name__)
    with perf.profiling("all", False) as profile:
        answer = service.query(query())
        profile.emit(answer.request_id, answer.status)
    assert profile.route == "investigate"
    stages = [
        e
        for line in caplog.messages
        if line.startswith("knowledge_stages ")
        for e in json.loads(line.split(" ", 1)[1])["stages"]
    ]
    assert sorted((e["service"], e["attempt"]) for e in stages if e["stage"] == "retrieval") == [
        ("invoices", 1),
        ("invoices", 2),
        ("payments", 1),
    ]
    assert {e["service"] for e in stages if e["stage"] == "planning"} == {"payments", "invoices"}
    assert sum(e["stage"] == "compose" for e in stages) == 1
