"""Use an actual ZIP boundary, compiled BDD, OpenAPI and Allure steps with synthetic data."""

import hashlib
import json

import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.services.evidence_planner import EvidencePlanner
from knowledge_assistant.application.services.knowledge_service import KnowledgeService
from knowledge_assistant.domain.models import Corpus
from knowledge_assistant.infrastructure.ingestion.http_examples import MAX_BYTES
from knowledge_assistant.infrastructure.ingestion.livedocs import documents_from_bundle, load_bundle
from knowledge_assistant.infrastructure.ingestion.reporting import bundle_report
from knowledge_assistant.infrastructure.retrieval.local_retriever import LocalRetriever

BODY = b'[{"name":"Aspen Phone","id":"abc","email":"private@example.org","token":"secret"}]'
ATTACHMENT = {"name": "Response JSON (200)", "type": "application/json", "source": "a.json"}


def ingest(
    bundle_factory,
    *,
    body=BODY,
    attachments=None,
    extra_operation=False,
    status="passed",
    linked=True,
    extra_media=False,
):
    response = {"schema": {"type": "array", "items": {"$ref": "#/components/schemas/Phone"}}}
    content = {"application/json": response}
    if extra_media:
        content["application/vnd.store+json"] = response
    get = {
        "operationId": "GetMobilePhones",
        "responses": {
            "200": {"description": "OK", "content": content},
            "400": {
                "description": "Error",
                "content": {
                    "application/problem+json": {
                        "schema": {"type": "object", "required": ["status"]}
                    }
                },
            },
        },
    }
    spec = {
        "openapi": "3.0.3",
        "paths": {"/mobile-phones": {"get": get}},
        "components": {
            "schemas": {
                "Phone": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {"name": {"type": "string"}},
                }
            }
        },
    }
    links = [{"operationId": "GetMobilePhones", "scenarios": ["BROWSE"]}]
    if extra_operation:
        spec["paths"]["/other"] = {"get": {**get, "operationId": "Other"}}
        links.append({"operationId": "Other", "scenarios": ["BROWSE"]})
    result = {
        "uuid": "actual-run",
        "name": "Browse" if linked else "Unrelated",
        "status": status,
        "observedResponse": {"body": "untrusted"},
        "steps": [
            {
                "name": "When I request phones",
                "steps": [
                    {
                        "name": "HTTP",
                        "attachments": [ATTACHMENT] if attachments is None else attachments,
                    }
                ],
            }
        ],
    }
    path, ref, _ = bundle_factory(
        {
            "bdd/mobile.feature": (
                b"Feature: Phones\n  @BROWSE\n  Scenario: Browse\n    When I request phones\n"
            ),
            "sources/openapi.json": json.dumps(spec).encode(),
            "sources/operation-links.json": json.dumps({"operations": links}).encode(),
            "allure-results/demo-result.json": json.dumps(result).encode(),
            "allure-results/a.json": body,
        }
    )
    meta, files = load_bundle(path, ref)
    docs = documents_from_bundle(meta, files, "pinned", ref["artifact"]["sha256"], "v1")
    run = next(d for d in docs if d.kind == "execution")
    counts = bundle_report(meta, ref, docs)["httpResponseEvidence"]
    assert counts == {run.payload["responseEvidence"]: 1}
    return docs, run


def ask(docs):
    corpus = Corpus(snapshot_id="pinned", version="v1", manifest_sha256="a" * 64, documents=docs)
    return KnowledgeService(corpus, LocalRetriever(corpus), EvidencePlanner()).query(
        Query(
            question="GET /mobile-phones, give me response",
            service="products",
            snapshot_id="pinned",
        )
    )


def test_response_survives_ingestion_and_grounded_lookup_without_indexing_body(bundle_factory):
    docs, run = ingest(bundle_factory)
    assert "Aspen Phone" not in run.content
    assert "private@example" not in run.model_dump_json()
    answer = ask(docs)
    observed = next(s for s in answer.sections if s.type == "scenario" and s.execution_status)
    assert observed.source_ids == [run.source.id]
    proof = observed.observed_response
    assert proof.body == [{"name": "Aspen Phone", "id": "[redacted]"}]
    assert proof.redacted and proof.sha256 == hashlib.sha256(BODY).hexdigest()
    assert proof.status_code == 200 and proof.execution_id == "actual-run"
    assert proof.operation_id == "GetMobilePhones" and proof.attachment == "a.json"
    assert "secret" not in answer.model_dump_json()
    assert all(
        s.observed_response is None
        for s in answer.sections
        if s.type == "scenario" and not s.execution_status
    )


def test_failed_run_with_valid_error_response_still_failed(bundle_factory):
    docs, _ = ingest(
        bundle_factory,
        body=b'{"status":400,"detail":"private"}',
        status="failed",
        attachments=[{**ATTACHMENT, "name": "Response JSON (400)"}],
    )
    answer = ask(docs)
    section = next(s for s in answer.sections if s.type == "scenario" and s.execution_status)
    assert section.execution_status == "failed" and answer.status == "partial"
    assert section.observed_response.media_type == "application/problem+json"
    assert section.observed_response.body == {"status": 400, "detail": "[redacted]"}


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"attachments": []}, "missing"),
        ({"attachments": [ATTACHMENT, ATTACHMENT]}, "ambiguous_attachment"),
        ({"linked": False}, "ambiguous_operation"),
        ({"extra_operation": True}, "ambiguous_operation"),
        ({"extra_media": True}, "unverified_schema"),
        ({"body": b"{"}, "invalid_json"),
        ({"body": b'[{"name":"a","name":"b"}]'}, "invalid_json"),
        ({"body": b"[{}]"}, "schema_mismatch"),
        ({"body": b" " * (MAX_BYTES + 1)}, "oversized"),
        ({"attachments": [{**ATTACHMENT, "name": "Expected response JSON (200)"}]}, "missing"),
        ({"attachments": [{**ATTACHMENT, "name": "Response JSON (204)"}]}, "no_body"),
        ({"attachments": [{**ATTACHMENT, "type": "text/plain"}]}, "unsupported_attachment"),
    ],
)
def test_unverified_attachments_do_not_become_examples(bundle_factory, kwargs, reason):
    _, run = ingest(bundle_factory, **kwargs)
    assert run.payload["responseEvidence"] == reason
    assert "observedResponse" not in run.payload


def test_old_snapshots_do_not_gain_made_up_bodies(bundle_factory):
    docs, run = ingest(bundle_factory)
    del run.payload["responseEvidence"]
    del run.payload["observedResponse"]
    answer = ask(docs)
    assert all(s.observed_response is None for s in answer.sections if s.type == "scenario")
    assert any("No verified Allure" in note for note in answer.limitations)


def test_setup_and_target_responses_do_not_get_mixed(bundle_factory):
    _, run = ingest(
        bundle_factory,
        attachments=[
            {**ATTACHMENT, "name": "Create shopping cart response JSON (200)"},
            ATTACHMENT,
        ],
    )
    assert run.payload["responseEvidence"] == "ambiguous_attachment"


def test_empty_list_is_a_real_response_and_polish_query_finds_it(bundle_factory):
    docs, _ = ingest(bundle_factory, body=b"[]")
    corpus = Corpus(snapshot_id="pinned", version="v1", manifest_sha256="b" * 64, documents=docs)
    answer = KnowledgeService(corpus, LocalRetriever(corpus), EvidencePlanner()).query(
        Query(
            question="Pokaż odpowiedź dla GET /mobile-phones",
            service="products",
            snapshot_id="pinned",
        )
    )
    section = next(s for s in answer.sections if s.type == "scenario" and s.execution_status)
    assert section.observed_response.body == []
    assert section.observed_response.redacted is False


def test_response_includes_separately_cited_definition_and_nested_run(bundle_factory):
    docs, run = ingest(bundle_factory)
    case = next(d for d in docs if d.kind == "scenario")
    run.payload.update(start=10, stop=1510)
    run.payload["steps"][0].update(start=20, stop=20, status="passed")
    answer = ask(docs)
    definitions = [s for s in answer.sections if s.type == "scenario" and not s.execution_status]
    executions = [s for s in answer.sections if s.type == "scenario" and s.execution_status]
    (expected,), (observed,) = definitions, executions
    assert expected.source_ids == [case.source.id]
    assert expected.steps[0].keyword == "When"
    assert expected.steps[0].text == "I request phones"
    assert expected.steps[0].status is None and expected.duration_ms is None
    assert observed.source_ids == [run.source.id]
    assert observed.duration_ms == 1500
    assert [(s.depth, s.text) for s in observed.steps] == [(0, "I request phones"), (1, "HTTP")]
    assert observed.steps[0].status == "passed"
    assert observed.steps[0].duration_ms == 0
    assert observed.steps[1].status is None and observed.steps[1].duration_ms is None
    assert observed.observed_response and observed.observed_response.status_code == 200


def test_response_does_not_infer_scenario_from_title_or_one_way_link(bundle_factory):
    docs, _ = ingest(bundle_factory)
    case = next(d for d in docs if d.kind == "scenario")
    case.payload["executionDocumentIds"] = []
    answer = ask(docs)
    assert not any(s.type == "scenario" and not s.execution_status for s in answer.sections)
