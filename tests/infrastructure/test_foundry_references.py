import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from knowledge_assistant.api.app import create_app
from knowledge_assistant.infrastructure.configuration.settings import Settings
from knowledge_assistant.infrastructure.planning.model_planner import ModelPlanner


@pytest.mark.parametrize(
    "fault",
    ["recover", "foreign", "source", "format", "refused", "incomplete", "mismatch", "no_citation"],
)
def test_foundry_selection_boundary(demo, caplog, fault):
    calls = []

    def create(**kwargs):
        entries = json.loads(kwargs["input"][1]["content"])["evidence"]
        doc = next(d for d in entries if d["kind"] == "api_contract")
        calls.append(entries)
        assert doc["documentId"].startswith("D") and len(doc["documentId"]) <= 3
        assert doc["sourceId"].startswith("S")
        ref = doc["documentId"]
        if fault == "foreign" or (fault == "recover" and len(calls) == 1):
            ref = "D999"
        if fault == "refused":
            return SimpleNamespace(
                status="completed",
                output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="refusal")])],
            )
        if fault == "incomplete":
            return SimpleNamespace(status="incomplete")
        sources = []
        if fault == "mismatch":
            sources = [next(d["sourceId"] for d in entries if d != doc)]
        if fault == "source":
            sources = ["private-unknown"]
        plan = dict(
            status="answered",
            limitations=[],
            sections=[
                dict(
                    type="explanation" if fault == "no_citation" else "api_contract",
                    title="Phone",
                    text="",
                    documentId=ref,
                    sourceIds=sources,
                    ruleIds=[],
                    generatedExampleJson=None,
                )
            ],
        )
        return SimpleNamespace(
            status="completed",
            output=[],
            output_text="private-invalid" if fault == "format" else json.dumps(plan),
        )

    planner = ModelPlanner(
        Settings(
            generation_mode="foundry",
            foundry_project_endpoint="https://foundry-dev.services.ai.azure.com/api/projects/store-dev",
            foundry_agent_name="ecommerce-knowledge-assistant",
        ),
        client=SimpleNamespace(responses=SimpleNamespace(create=create), close=lambda: None),
    )
    with TestClient(create_app(corpus=demo.corpus, planner=planner)) as client:
        r = client.post(
            "/api/v1/query",
            json=dict(
                question="Explain mobile phone creation and validation examples",
                service="products",
                snapshotId="demo-v1",
            ),
        )
    if fault != "recover":
        assert r.status_code == 503
        assert r.json()["code"] == "answer_verification_failed"
        assert len(calls) == (1 if fault in ("refused", "incomplete") else 2)
        assert "private-" not in caplog.text + r.text
        reason = {
            "foreign": "model_reference",
            "source": "model_reference",
            "mismatch": "model_reference",
            "no_citation": "model_reference",
            "format": "model_format",
        }.get(fault, "model_completion")
        assert f"trace_id={r.headers['X-Request-ID']} reason={reason}" in caplog.text
        return
    assert r.status_code == 200, r.text
    assert len(calls) == 2 and calls[0] == calls[1]
    contract = next(d for d in demo.corpus.documents if d.kind == "api_contract")
    assert r.json()["sections"][0]["sourceIds"] == [contract.source.id]


def test_local_labels_cannot_cross_rules_or_cite_an_omitted_scenario():
    from knowledge_assistant.application.planning import AnswerPlan
    from knowledge_assistant.domain.errors import ModelSelectionError
    from knowledge_assistant.infrastructure.planning.references import EvidenceReferences

    body = {
        "evidence": [
            dict(
                kind="execution",
                documentId="exec",
                sourceId="run",
                matchedExpectedScenarios=["scenario", "outside"],
            ),
            dict(documentId="scenario", sourceId="bdd", kind="scenario"),
            dict(documentId="policy2", sourceId="source2", kind="validation"),
            dict(
                kind="validation",
                documentId="policy",
                sourceId="source",
                rules=[dict(ruleId="rule-id")],
            ),
        ]
    }
    refs = EvidenceReferences(body)
    assert refs.body["evidence"][0]["matchedExpectedScenarios"] == ["D2"]
    assert body["evidence"][0]["matchedExpectedScenarios"] == ["scenario", "outside"]
    plan = AnswerPlan(
        status="answered",
        limitations=[],
        sections=[
            dict(
                type="validation",
                title="Rule",
                text="",
                documentId="D3",
                sourceIds=["S3"],
                ruleIds=["R4.1"],
                generatedExampleJson=None,
            )
        ],
    )
    with pytest.raises(ModelSelectionError):
        refs.restore(plan)


@pytest.mark.parametrize("elapsed,expected", [(5, [45, 40]), (39, [45]), (46, [45])])
def test_foundry_retry_shares_model_deadline(demo, monkeypatch, elapsed, expected):
    from knowledge_assistant.application.errors import DependencyUnavailableError
    from knowledge_assistant.application.services.answer_mapping import AnswerMapping, Profile
    from knowledge_assistant.domain.errors import ModelFormatError
    from knowledge_assistant.infrastructure.planning import model_planner

    now = 100
    monkeypatch.setattr(model_planner, "monotonic", lambda: now)
    timeouts = []

    def with_options(*, timeout, max_retries):
        assert max_retries == 0
        timeouts.append(timeout)
        return client

    def create(**kwargs):
        nonlocal now
        now += elapsed
        return SimpleNamespace(status="completed", output=[], output_text="bad json")

    client = SimpleNamespace(with_options=with_options, responses=SimpleNamespace(create=create))
    planner = ModelPlanner(
        Settings(
            generation_mode="foundry",
            foundry_project_endpoint="https://foundry-dev.services.ai.azure.com/api/projects/store-dev",
            foundry_agent_name="ecommerce-knowledge-assistant",
        ),
        client=client,
    )
    mapping = AnswerMapping(Profile.CROSS_SERVICE, (), True, model_deadline=145)
    docs = [d for d in demo.corpus.documents if d.kind == "flow"]
    with pytest.raises(ModelFormatError):
        planner.plan_with_profile("Explain checkout", docs, mapping)
    now = 146
    with pytest.raises(DependencyUnavailableError):
        planner.plan_with_profile("Explain checkout", docs, mapping)
    assert timeouts == expected


@pytest.mark.parametrize("compact", [True, False])
def test_multi_foundry_accepts_both_shapes_and_rejects_foreign_labels(demo, compact):
    from time import monotonic

    from knowledge_assistant.application.services.answer_mapping import AnswerMapping, Profile
    from knowledge_assistant.domain.errors import ModelSelectionError

    label = "D1"
    calls = []

    def create(**kwargs):
        schema = json.loads(kwargs["input"][0]["content"].splitlines()[-1])
        assert schema["title"] == "CompactPlan"
        calls.append(label)
        section = dict(type="api_contract", documentId=label)
        if not compact:
            section.update(
                title="Contract", text="", ruleIds=[], sourceIds=[], generatedExampleJson=None
            )
        return SimpleNamespace(
            status="completed",
            output=[],
            output_text=json.dumps(dict(status="answered", sections=[section], limitations=[])),
        )

    client = SimpleNamespace(
        responses=SimpleNamespace(create=create), with_options=lambda **_: client
    )
    model = ModelPlanner(
        Settings(
            generation_mode="foundry",
            foundry_project_endpoint="https://foundry-dev.services.ai.azure.com/api/projects/store-dev",
            foundry_agent_name="ecommerce-knowledge-assistant",
        ),
        client=client,
    )
    mapping = AnswerMapping(Profile.CROSS_SERVICE, (), True, model_deadline=monotonic() + 45)
    doc = next(d for d in demo.corpus.documents if d.kind == "api_contract")
    plan = model.plan_with_profile("Show contract", [doc], mapping)
    assert plan.sections[0].source_ids == [doc.source.id]
    assert plan.sections[0].document_id == doc.id
    label = "D999"
    with pytest.raises(ModelSelectionError):
        model.plan_with_profile("Show contract", [doc], mapping)
    assert calls == ["D1", "D999", "D999"]


@pytest.mark.parametrize(
    "section",
    [
        dict(type="explanation", title="Title", text="Missing citation"),
        dict(type="validation", documentId="D1"),
        dict(type="scenario"),
        dict(type="api_contract", documentId="D1", extra="unexpected"),
    ],
)
def test_compact_plan_still_requires_evidence(section):
    from pydantic import ValidationError

    from knowledge_assistant.infrastructure.planning.references import CompactPlan

    with pytest.raises(ValidationError):
        CompactPlan.model_validate(dict(status="answered", sections=[section], limitations=[]))
