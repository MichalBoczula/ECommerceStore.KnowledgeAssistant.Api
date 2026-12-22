import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import BadRequestError

from knowledge_assistant.application.planning import AnswerPlan
from knowledge_assistant.cli import main
from knowledge_assistant.infrastructure.retrieval.local_retriever import LocalRetriever


@pytest.fixture
def run(monkeypatch, tmp_path):
    def execute(*args, code=0):
        report = tmp_path / "result.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "knowledge",
                "benchmark",
                "--suite",
                "evaluation/benchmark-demo.json",
                "--corpus",
                "examples/demo-corpus.json",
                "--report",
                str(report),
                "--allow-demo",
                *args,
            ],
        )
        if code:
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == code
        else:
            main()
        return json.loads(report.read_text()) if report.exists() else None

    return execute


def test_paired_demo_and_regression_floor(run, monkeypatch):
    calls = []
    raw = LocalRetriever.raw_hits

    def search(self, query, limit):
        calls.append(query.question)
        return raw(self, query, limit)

    monkeypatch.setattr(LocalRetriever, "raw_hits", search)
    report = run()
    assert report["pairedSummary"] == report["summary"]
    assert report["snapshotId"] == "demo-v1"
    assert report["isDemo"] and report["deployment"] is None
    assert len(set(calls)) == len(calls) == len(report["cases"]) == 6
    cases = {case["id"]: case for case in report["cases"]}
    for name, floor in {"full": 5, "rag": 5, "expanded": 4}.items():
        summary = report["summary"][name]
        assert summary["completed"] == 6 and summary["passed"] >= floor
        assert summary["meanGenerationUsd"] is None and summary["meanInputTokens"] is None
        row = cases["unsupported-dependency"]["arms"][name]
        assert row["status"] == "not_found" and not row["sources"]
        assert row["judge"] is None and row["deterministic"]["factRecall"] is None
    combined = cases["combined"]
    assert combined["arms"]["rag"]["deterministic"]["factRecall"] == 1
    if combined["arms"]["expanded"]["deterministic"]["factRecall"] < 1:
        assert combined["reviewRequired"]


def test_budget_does_not_clip_full_or_skip_other_arms(run):
    report = run("--max-bytes", "8500", "--case-id", "rules", code=1)
    arms = report["cases"][0]["arms"]
    assert report["pairedSummary"]["rag"]["total"] == 0
    assert arms["full"]["outcome"] == "context_overflow"
    assert len(arms["full"]["documentIds"]) == 7
    assert "deterministic" not in arms["full"]
    assert arms["rag"]["outcome"] == arms["expanded"]["outcome"] == "completed"


@pytest.mark.parametrize(
    "args",
    [
        ("--top-k", "0"),
        ("--input-usd-per-million", "1"),
        ("--report", "examples/demo-corpus.json"),
        ("--suite", "evaluation/benchmark-products.json"),
    ],
)
def test_bad_inputs_before_cloud(run, args):
    assert run("--generation-mode", "azure", *args, code=2) is None


def test_azure_usage_and_provider_overflow(run, monkeypatch):
    requests = []

    def parse(**kwargs):
        body = json.loads(kwargs["input"])
        requests.append((kwargs["model"], body))
        if len(requests) == 1:
            response = httpx.Response(400, request=httpx.Request("POST", "https://example.org"))
            raise BadRequestError(
                "too long", response=response, body={"code": "context_length_exceeded"}
            )
        return SimpleNamespace(
            status="completed",
            output=[],
            output_parsed=AnswerPlan(status="not_found", sections=[], limitations=["No evidence"]),
            usage=SimpleNamespace(input_tokens=200, output_tokens=50),
        )

    client = SimpleNamespace(responses=SimpleNamespace(parse=parse), close=lambda: None)
    monkeypatch.setattr(
        "knowledge_assistant.infrastructure.planning.model_planner.openai_client", lambda s: client
    )
    monkeypatch.setenv("KA_OPENAI_ENDPOINT", "https://example.openai.azure.com/openai/v1/")
    monkeypatch.setenv("KA_CHAT_DEPLOYMENT", "fixed")
    monkeypatch.setenv("KA_EMBEDDING_DEPLOYMENT", "embedding")
    report = run(
        "--case-id",
        "rules",
        "--generation-mode",
        "azure",
        "--input-usd-per-million",
        "2",
        "--output-usd-per-million",
        "8",
        code=1,
    )
    assert len(requests) == 3
    assert len({(model, b["question"]) for model, b in requests}) == 1
    assert report["deployment"] == "fixed"
    full = requests[0][1]["evidence"]
    docs = json.loads(Path("examples/demo-corpus.json").read_text())["documents"]
    assert [d["payload"] for d in full] == [d["payload"] for d in docs]
    assert report["summary"]["full"]["overflows"] == 1
    for name in ("rag", "expanded"):
        row = report["cases"][0]["arms"][name]
        assert row["generationUsd"] == pytest.approx(0.0008)
        assert row["inputTokens"] == 200 and row["outputTokens"] == 50
        assert not row["deterministic"]["citationCheck"]
