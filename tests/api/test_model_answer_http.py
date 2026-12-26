import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from knowledge_assistant.api.app import create_app
from knowledge_assistant.application.planning import AnswerPlan, PlanSection
from knowledge_assistant.infrastructure.configuration.settings import Settings
from knowledge_assistant.infrastructure.planning.model_planner import ModelPlanner

QUESTION = "Explain mobile phone validation and give me the JSON contract to create a mobile phone"


def model(invent=False, include_sources=True):
    def parse(**kwargs):
        evidence = json.loads(kwargs["input"])["evidence"]
        sections = []
        for doc in evidence:
            if doc["kind"] not in {"validation", "api_contract"}:
                continue
            sections.append(
                PlanSection(
                    type=doc["kind"],
                    title="Model label",
                    text="",
                    document_id=doc["documentId"],
                    rule_ids=(
                        ["made-up"] if invent else [r["ruleId"] for r in doc.get("rules", [])]
                    ),
                    generated_example_json=None,
                    source_ids=[doc["sourceId"]] if include_sources else [],
                ),
            )
        return SimpleNamespace(
            status="completed",
            output=[],
            output_parsed=AnswerPlan(status="answered", sections=sections, limitations=[]),
        )

    return ModelPlanner(
        Settings(
            openai_endpoint="https://example.openai.azure.com/openai/v1/",
            embedding_deployment="test",
            chat_deployment="test",
        ),
        client=SimpleNamespace(responses=SimpleNamespace(parse=parse), close=lambda: None),
    )


def test_model_plan_becomes_ordered_original_rule_and_contract_sections(demo):
    with TestClient(create_app(corpus=demo.corpus, planner=model(include_sources=False))) as client:
        response = client.post(
            "/api/v1/query",
            json={"question": QUESTION, "service": "products", "snapshotId": "demo-v1"},
        )
    assert response.status_code == 200
    answer = response.json()
    assert answer["answerMode"] == "model" and answer["isDemo"] is True
    assert [s["type"] for s in answer["sections"]] == ["validation", "api_contract"]
    assert answer["sections"][1]["requestSchema"] == demo.schema
    assert answer["sections"][1]["exampleRequest"] == demo.example
    sources = {doc.kind: doc.source.id for doc in demo.corpus.documents}
    assert answer["sections"][0]["sourceIds"] == [sources["validation"]]
    assert answer["sections"][1]["sourceIds"] == [sources["api_contract"]]
    assert all(
        rule["sourceIds"] == [sources["validation"]] for rule in answer["sections"][0]["rules"]
    )


def test_invented_rule_ids_return_safe_problem_details(demo, caplog):
    with TestClient(
        create_app(corpus=demo.corpus, planner=model(invent=True)), raise_server_exceptions=False
    ) as client:
        response = client.post(
            "/api/v1/query",
            json={"question": QUESTION, "service": "products", "snapshotId": "demo-v1"},
        )
    assert response.status_code == 503
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["code"] == "answer_verification_failed"
    assert "made-up" not in response.text and "made-up" not in caplog.text


@pytest.mark.parametrize("aliases,expected", [(0, 503), (1, 200), (2, 503)])
def test_recovery_requires_unique_pinned_faq_even_when_retrieval_returns_contracts(
    demo, aliases, expected
):
    from knowledge_assistant.domain.errors import ModelFormatError

    class Broken:
        mode = "model"

        def plan(self, question, documents):
            raise ModelFormatError("private output")

    corpus = demo.corpus.model_copy(deep=True)
    doc = next(d for d in corpus.documents if d.kind == "api_contract")
    question = "What information is needed for a mobile phone?"
    if aliases:
        doc.payload["faqAliases"] = {"FAQ": question}
    if aliases == 2:
        other = doc.model_copy(deep=True)
        other.id = other.source.id = "second"
        other.operation_id = "second"
        other.payload.update(operationId="second", path="/other")
        corpus.documents.append(other)
    with TestClient(create_app(corpus=corpus, planner=Broken())) as api:
        res = api.post(
            "/api/v1/query", json=dict(question=question, service="products", snapshotId="demo-v1")
        )
    assert res.status_code == expected
    assert "private output" not in res.text
    if expected == 200:
        assert res.json()["answerMode"] == "evidence" and res.json()["status"] == "partial"
        assert res.json()["sections"][0]["sourceIds"] == [doc.source.id]


@pytest.mark.parametrize(
    "question",
    [
        "Delete phone already inactive again what return?",
        "Co zwróci ponowne usunięcie nieaktywnego telefonu?",
    ],
)
@pytest.mark.parametrize("failure", ["selection", "format", "completion", "assembly", "scope"])
def test_inactive_delete_recovers_only_a_verified_contract(demo, question, failure):
    from knowledge_assistant.application.errors import AnswerAssemblyError
    from knowledge_assistant.domain.errors import (
        ModelCompletionError,
        ModelFormatError,
        ModelSelectionError,
    )

    class Broken:
        mode = "model"

        def plan(self, question, documents):
            raise {
                "selection": ModelSelectionError(),
                "format": ModelFormatError(),
                "completion": ModelCompletionError(),
                "assembly": AnswerAssemblyError("wrong_source_type", "private"),
                "scope": AnswerAssemblyError("invalid_evidence_scope", "private"),
            }[failure]

    corpus = demo.corpus.model_copy(deep=True)
    doc = next(d for d in corpus.documents if d.kind == "api_contract")
    doc.operation_id = "DeleteMobilePhone"
    doc.payload.update(
        operationId=doc.operation_id,
        method="DELETE",
        path="/mobile-phones/{id}",
        operation={"description": "A repeated delete is a no-op."},
    )
    with TestClient(create_app(corpus=corpus, planner=Broken())) as api:
        res = api.post(
            "/api/v1/query", json=dict(question=question, service="products", snapshotId="demo-v1")
        )
    assert "private" not in res.text
    if failure == "scope":
        assert res.status_code == 503
        return
    assert res.status_code == 200
    a = res.json()
    assert a["status"] == "partial" and a["answerMode"] == "evidence"
    assert a["sections"][0]["description"] == "A repeated delete is a no-op."
    assert a["sections"][0]["sourceIds"] == [doc.source.id]
