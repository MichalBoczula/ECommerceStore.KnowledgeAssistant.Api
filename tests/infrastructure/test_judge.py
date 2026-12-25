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


def test_lossless_packet_nested_duplicates_and_utf8():
    from knowledge_assistant.application.evaluation.packets import prepare

    nested = {"rules": ["ż" * 14000] * 3}
    content = "Nagłówek\n" + json.dumps(nested, ensure_ascii=False, indent=2)
    doc = {"content": content, "payload": {"value": nested, "second": nested}}
    packet = {"answer": {"sections": [{"sourceIds": ["s1"]}]}, "documents": [doc]}
    data, mode = prepare(packet)
    assert mode == "shared" and len(data) < 128000
    result = json.loads(data)

    def expand(v):
        if isinstance(v, list):
            return [expand(x) for x in v]
        if isinstance(v, dict):
            if "$shared" in v:
                return expand(result["sharedValues"][v["$shared"]])
            return {k: expand(x) for k, x in v.items()}
        return v

    restored = expand(result["documents"][0])
    text = restored["content"]
    restored["content"] = text["prefix"] + json.dumps(
        text["json"], indent=2, ensure_ascii=text["ascii"]
    )
    assert restored == doc and result["answer"] == packet["answer"]
    doc["payload"]["$shared"] = 0
    assert prepare(packet)[1] == "original"


def test_extended_requires_opt_in_and_preserves_cutoff(subject):
    service, q, answer = subject
    answer.limitations = ["x" * 150000]
    client = Mock()
    client.responses.parse.return_value = SimpleNamespace(
        status="completed", usage=None, output_parsed=Verdict(**GOOD)
    )
    assert judge.review(service, client, "reviewer", q)["outcome"] == "over_budget"
    assert judge.review(service, client, "reviewer", q, extended=True)["outcome"] == "pass"
    assert client.responses.parse.call_args.kwargs["max_output_tokens"] == 4096
    answer.limitations = ["ą" * 200000]
    assert judge.review(service, client, "reviewer", q, extended=True)["outcome"] == "over_budget"
    assert client.responses.parse.call_count == 1


def test_offline_conversation_cli(monkeypatch, tmp_path):
    report = tmp_path / "report.json"
    monkeypatch.setattr(judge, "openai_client", lambda *_: pytest.fail("provider called"))
    command(
        monkeypatch,
        report,
        "--suite",
        "evaluation/conversations.json",
        "--case-id",
        "products-contract",
        "--conversations",
        "--offline",
    )
    data = json.loads(report.read_bytes())
    assert data["summary"]["successfulConversations"] == 1
    assert data["summary"]["successfulFollowUps"] == 1
    assert data["summary"]["graded"] == 0
    assert "Pokaż" not in report.read_text()
    with pytest.raises(SystemExit) as exc:
        command(
            monkeypatch,
            report,
            "--suite",
            "evaluation/conversations.json",
            "--case-id",
            "products-contract",
            "--conversations",
            "--offline",
            "--max-cases",
            "1",
        )
    assert exc.value.code == 2


def test_conversation_checks_continuity_before_sending_history(subject):
    from knowledge_assistant.infrastructure.evaluation.conversations import (
        Dialogue,
        evaluate_dialogues,
    )

    service, q, answer = subject
    client = Mock()
    client.responses.parse.return_value = SimpleNamespace(
        status="completed", usage=None, output_parsed=Verdict(**GOOD)
    )
    args = SimpleNamespace(offline=False, judge_deployment="reviewer", extended_packets=False)
    case = Dialogue(
        id="test",
        service="products",
        turns=[
            dict(question=t, sections=["api_contract"], services=["products"])
            for t in (q.question, "Show the response")
        ],
    )
    rows, summary = evaluate_dialogues(service, client, args, [case], judge.assess)
    assert summary["successfulConversations"] == 1
    assert service.query.call_args.args[0].conversation == answer.conversation
    packet = json.loads(client.responses.parse.call_args.kwargs["input"])
    assert packet["previousQuestions"] == [q.question] and "expectedServices" not in packet
    answer.conversation.snapshot_id = "changed"
    rows, summary = evaluate_dialogues(service, client, args, [case], judge.assess)
    assert [r["outcome"] for r in rows] == ["context_mismatch", "blocked"]
    assert client.responses.parse.call_count == 2
