import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openai import OpenAI

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.evaluation.judge import Verdict, statistics
from knowledge_assistant.application.services.evidence_planner import EvidencePlanner
from knowledge_assistant.application.services.knowledge_service import KnowledgeService
from knowledge_assistant.cli import main
from knowledge_assistant.infrastructure.evaluation import judge
from knowledge_assistant.infrastructure.retrieval.local_retriever import LocalRetriever

GOOD = dict(
    relevance="good",
    groundedness="good",
    completeness="good",
    citations="good",
    issues=[],
    affected_sections=[],
)
SUITE = Path("evaluation/semantic-660.json")


def command(monkeypatch, report, *args):
    monkeypatch.setenv("KA_OPENAI_ENDPOINT", "https://example.invalid/openai/v1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "knowledge",
            "judge",
            "--suite",
            str(SUITE),
            "--corpus",
            "examples/demo-corpus.json",
            "--allow-demo",
            "--report",
            str(report),
            "--judge-deployment",
            "reviewer",
            *args,
        ],
    )
    main()


def test_cli_real_sdk_wire_contract_and_private_report(monkeypatch, tmp_path):
    sent = []

    def respond(request):
        sent.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "resp_123",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_123",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {"type": "output_text", "text": json.dumps(GOOD), "annotations": []}
                        ],
                    }
                ],
                "usage": {"input_tokens": 111, "output_tokens": 22, "total_tokens": 133},
            },
        )

    def client(settings):
        return OpenAI(
            api_key="private-value",
            base_url=settings.openai_endpoint,
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        )

    monkeypatch.setattr(judge, "openai_client", client)
    report = tmp_path / "result.json"
    command(monkeypatch, report, "--case-id", "PROD-FAQ-01-english")
    data = json.loads(report.read_text())
    assert data["summary"]["outcomes"] == {"pass": 1}
    assert data["judgeTokens"] == {"inputTokens": 111, "outputTokens": 22}
    assert len(sent) == 1 and sent[0]["store"] is False and sent[0]["model"] == "reviewer"
    packet = json.loads(sent[0]["input"])
    assert (
        packet["question"] not in report.read_text() and "private-value" not in report.read_text()
    )
    assert "PROD-FAQ" not in sent[0]["input"]
    assert {d["id"] for d in packet["documents"]} == {
        sid for s in packet["answer"]["sections"] for sid in s["sourceIds"]
    }


@pytest.mark.parametrize(
    "args",
    [
        ("--case-id", "unknown"),
        ("--case-id", "MULTI-01-polish"),
        ("--case-id", "PROD-FAQ-01-english", "--max-cases", "0"),
        ("--case-id", "PROD-FAQ-01-english", "--report", str(SUITE)),
    ],
)
def test_preflight_before_client(monkeypatch, tmp_path, args):
    monkeypatch.setattr(judge, "openai_client", lambda *_: pytest.fail("unexpected provider"))
    with pytest.raises(SystemExit) as exc:
        command(monkeypatch, tmp_path / "result", *args)
    assert exc.value.code == 2


def test_all_semantic_scopes_and_explicit_budget():
    args = SimpleNamespace(suite=SUITE, case_id=[], max_cases=660)
    corpus = SimpleNamespace(
        documents=[
            SimpleNamespace(source=SimpleNamespace(service=s))
            for s in ("products", "users", "payments", "invoices")
        ]
    )
    queries, scopes = judge.cases(
        args, SimpleNamespace(documents=corpus.documents, snapshot_id="snap")
    )
    assert scopes["MULTI-01-polish"] == ["products", "users"]
    assert Counter(q.service for q in queries.values()) == {
        "all": 180,
        "users": 120,
        "invoices": 120,
        "payments": 120,
        "products": 120,
    }
    assert all(q.snapshot_id == "snap" for q in queries.values())


@pytest.fixture
def subject(demo):
    service = KnowledgeService(demo.corpus, LocalRetriever(demo.corpus), EvidencePlanner())
    q = Query(question="POST /mobile-phones, response", service="products", snapshot_id="demo-v1")
    answer = service.query(q).model_copy(deep=True)
    assert answer.sections
    service.query = Mock(return_value=answer)
    return service, q, answer


@pytest.mark.parametrize("defect", ["source", "snapshot", "section", "budget", "empty", "query"])
def test_ungradable_never_sent(subject, defect, monkeypatch):
    service, q, answer = subject
    client = Mock()
    expected = "invalid_evidence"
    if defect == "source":
        answer.sources[0].commit_sha = "a" * 40
    if defect == "snapshot":
        answer.snapshot_id = "stale"
    if defect == "section":
        answer.sections[0].source_ids = ["foreign"]
    if defect == "budget":
        monkeypatch.setattr(judge, "MAX_BYTES", 1)
        expected = "over_budget"
    if defect == "empty":
        answer.sections = []
        answer.sources = []
        answer.status = "not_found"
        expected = "no_evidence"
    if defect == "query":
        service.query.side_effect = RuntimeError("secret")
        expected = "query_error"
    row = judge.review(service, client, "reviewer", q)
    assert row["outcome"] == expected and "secret" not in str(row)
    client.responses.parse.assert_not_called()


def test_review_and_provider_errors_not_counted_as_pass(subject):
    service, q, answer = subject
    client = Mock()
    verdict = Verdict(
        **{**GOOD, "groundedness": "poor", "issues": ["unsupported_fact"], "affected_sections": [1]}
    )
    client.responses.parse.side_effect = [
        SimpleNamespace(status="completed", usage=None, output_parsed=verdict),
        SimpleNamespace(status="incomplete", usage=None, output_parsed=None),
        TimeoutError("secret"),
    ]
    rows = [judge.review(service, client, "model", q) for _ in range(3)]
    result = statistics(rows)
    assert result["graded"] == 1 and result["meanScores"]["groundedness"] == 0
    assert result["outcomes"] == {"review": 1, "invalid_verdict": 1, "judge_error": 1}
    assert "secret" not in str(rows)


@pytest.mark.parametrize(
    "change", [{"issues": ["off_topic"]}, {"relevance": "poor"}, {"affected_sections": [42]}]
)
def test_invalid_verdict(change):
    with pytest.raises(ValueError):
        Verdict(**{**GOOD, **change}).result(1)
