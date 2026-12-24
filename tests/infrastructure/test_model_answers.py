import json
from types import SimpleNamespace

import httpx
import pytest
from openai import BadRequestError, OpenAIError

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.errors import DependencyUnavailableError
from knowledge_assistant.application.planning import AnswerPlan, PlanSection
from knowledge_assistant.application.services.evidence_catalog import policy_rules
from knowledge_assistant.application.services.evidence_planner import EvidencePlanner
from knowledge_assistant.application.services.knowledge_service import KnowledgeService
from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.infrastructure.configuration.settings import Settings
from knowledge_assistant.infrastructure.planning.evidence_context import (
    MAX_INPUT_BYTES,
    build_context,
    encoded,
    schema_context,
)
from knowledge_assistant.infrastructure.planning.model_planner import ModelPlanner, RequestExample

QUESTION = "Explain mobile phone validation and give me the JSON contract to create a mobile phone"


def planner(callback):
    client = SimpleNamespace(responses=SimpleNamespace(parse=callback), close=lambda: None)
    return ModelPlanner(
        Settings(
            openai_endpoint="https://example.openai.azure.com/openai/v1/",
            embedding_deployment="test-embedding",
            chat_deployment="configured-chat",
        ),
        client=client,
    )


def response(plan, status="completed", refusal=False):
    return SimpleNamespace(
        status=status,
        output_parsed=plan,
        output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="refusal")])]
        if refusal
        else [],
    )


def test_model_gets_a_compact_rule_catalog_and_preserves_the_configured_deployment(demo):
    docs = demo.corpus.documents
    for doc in docs:
        doc.payload["privateUnusedPayload"] = "must-not-be-sent"
    calls = []

    def parse(**kwargs):
        calls.append(kwargs)
        assert "must-not-be-sent" not in kwargs["input"]
        context = json.loads(kwargs["input"])
        policy = next(e for e in context["evidence"] if e["kind"] == "validation")
        assert policy["rules"][0]["ruleId"].startswith("rule-")
        assert "Do not fill gaps" in kwargs["instructions"]
        assert "validation-analysis (v1)" in kwargs["instructions"]
        assert QUESTION not in kwargs["instructions"]
        return response(EvidencePlanner().plan(QUESTION, docs))

    result = planner(parse).plan(QUESTION, docs)
    assert result.sections[0].rule_ids
    assert len(calls) == 1 and calls[0]["store"] is False
    assert calls[0]["model"] == "configured-chat" and calls[0]["text_format"] is AnswerPlan


@pytest.mark.parametrize(
    "status,refusal", [("incomplete", False), ("failed", False), ("completed", True)]
)
def test_incomplete_or_refused_responses_never_become_answers(demo, status, refusal):
    plan = EvidencePlanner().plan(QUESTION, demo.corpus.documents)
    with pytest.raises(EvidenceVerificationError):
        planner(lambda **_: response(plan, status, refusal)).plan(QUESTION, demo.corpus.documents)


@pytest.mark.parametrize(
    "failure", [ValueError("private model output"), OpenAIError("private provider")]
)
def test_parse_and_provider_failures_are_controlled_without_retrying_with_demo(demo, failure):
    calls = []

    def fail(**kwargs):
        calls.append(True)
        raise failure

    error = (
        EvidenceVerificationError if isinstance(failure, ValueError) else DependencyUnavailableError
    )
    with pytest.raises(error):
        planner(fail).plan(QUESTION, demo.corpus.documents)
    assert calls == [True]


def test_no_parsed_output_is_rejected(demo):
    with pytest.raises(EvidenceVerificationError):
        planner(lambda **_: response(None)).plan(QUESTION, demo.corpus.documents)


def test_model_failure_diagnostics_exclude_provider_content(demo, caplog):
    def fail(**kwargs):
        raise BadRequestError(
            "private provider message",
            response=httpx.Response(
                400, request=httpx.Request("POST", "https://example.com/openai/v1/responses")
            ),
            body={"code": "private provider detail"},
        )

    with pytest.raises(DependencyUnavailableError):
        planner(fail).plan(QUESTION, demo.corpus.documents)
    assert "HTTP 400 (unclassified)" in caplog.text
    assert "private provider" not in caplog.text
    assert QUESTION not in caplog.text


def test_output_budget_exhaustion_is_identifiable(demo, caplog):
    result = response(None, status="incomplete")
    result.incomplete_details = SimpleNamespace(reason="max_output_tokens")
    with pytest.raises(EvidenceVerificationError, match="did not complete"):
        planner(lambda **_: result).plan(QUESTION, demo.corpus.documents)
    assert "Model response incomplete: max_output_tokens" in caplog.text


def test_rule_from_retrieved_but_omitted_content_is_not_authorized(demo):
    docs = demo.corpus.documents
    policy = next(d for d in docs if d.kind == "validation")
    policy.payload.pop("normalizedRules", None)
    policy.payload["value"]["rules"] = [{"field": "name", "description": "x" * 20000}]
    identity = next(iter(policy_rules(policy)))
    plan = AnswerPlan(
        status="answered",
        limitations=[],
        sections=[
            PlanSection(
                type="validation",
                title="Validation",
                text="",
                document_id=policy.id,
                rule_ids=[identity],
                generated_example_json=None,
                source_ids=[policy.source.id],
            )
        ],
    )
    context = build_context(QUESTION, docs)
    assert identity not in context.rules[policy.id]
    with pytest.raises(EvidenceVerificationError):
        planner(lambda **_: response(plan)).plan(QUESTION, docs)


def test_context_is_bounded_and_omitted_content_is_reported(demo):
    source = next(d for d in demo.corpus.documents if d.kind == "scenario")
    docs = []
    for index in range(40):
        doc = source.model_copy(deep=True)
        doc.id, doc.source.id = f"doc-{index}", f"source-{index}"
        doc.content = "📱" * 5000
        docs.append(doc)
    context = build_context("Explain the documented scenarios", docs)
    assert len(encoded(context.body)) <= MAX_INPUT_BYTES
    assert context.limited and len(context.document_sources) < len(docs)
    selected = context.body["evidence"][0]
    plan = AnswerPlan(
        status="answered",
        limitations=[],
        sections=[
            PlanSection(
                type="scenario",
                title="Scenario",
                text="",
                document_id=selected["documentId"],
                rule_ids=[],
                generated_example_json=None,
                source_ids=[selected["sourceId"]],
            )
        ],
    )
    checked = context.check(plan)
    assert checked.status == "partial" and checked.limitations


def test_only_reachable_local_component_schemas_are_sent():
    payload = {
        "requestSchema": {"$ref": "#/components/schemas/Node"},
        "referenceSchemas": {
            "Node": {
                "type": "object",
                "properties": {"child": {"$ref": "#/components/schemas/Node"}},
            },
            "Unused": {"description": "x" * 100000},
        },
    }
    result = schema_context(payload)
    assert set(result["referenceSchemas"]) == {"Node"}
    assert len(encoded(result)) < 1000


def test_oversized_contract_stays_hydratable_but_cannot_authorize_generation(demo):
    docs = demo.corpus.documents
    contract = next(d for d in docs if d.kind == "api_contract")
    contract.payload.update(
        requestSchema={"description": "x" * 30000}, exampleRequest=None, hasDocumentedExample=False
    )
    plan = EvidencePlanner().plan(QUESTION, docs)
    plan.sections[-1].generated_example_json = "{}"
    checked = planner(lambda **_: response(plan)).plan(QUESTION, docs)
    assert checked.sections[-1].document_id == contract.id
    assert checked.sections[-1].generated_example_json is None
    assert checked.status == "partial"


@pytest.mark.parametrize(
    ("first_example", "second_example", "uses_retry"),
    [
        (None, "valid", True),
        ("{}", "valid", True),
        (None, "{}", True),
        ("valid", None, False),
    ],
)
def test_explicit_request_example_is_retried_once_and_checked_against_original_schema(
    demo, first_example, second_example, uses_retry
):
    docs = demo.corpus.documents
    contract = next(d for d in docs if d.kind == "api_contract")
    contract.payload.update(exampleRequest=None, hasDocumentedExample=False)
    plan = EvidencePlanner().plan(QUESTION, docs)
    valid = json.dumps(demo.example)
    plan.sections[-1].generated_example_json = valid if first_example == "valid" else first_example
    calls = []

    def parse(**kwargs):
        calls.append(kwargs["text_format"])
        if kwargs["text_format"] is AnswerPlan:
            return response(plan)
        assert json.loads(kwargs["input"]) == {
            "method": "POST",
            "path": "/mobile-phones",
            "requestSchema": demo.schema,
            "referenceSchemas": {},
        }
        return response(RequestExample(example_json=valid if second_example == "valid" else "{}"))

    result = planner(parse).plan(QUESTION + " Include a JSON request body example.", docs)
    assert calls == ([AnswerPlan, RequestExample] if uses_retry else [AnswerPlan])
    expected = valid if first_example == "valid" or second_example == "valid" else first_example
    assert result.sections[-1].generated_example_json == expected


def test_unrelated_question_can_return_not_found_without_an_invented_answer(demo):
    empty = AnswerPlan(status="not_found", sections=[], limitations=["No relevant evidence."])
    result = planner(lambda **_: response(empty)).plan("Explain astronomy", demo.corpus.documents)
    assert result.status == "not_found" and result.sections == []


def test_shared_budget_bounds_actual_model_inputs_and_preserves_citations(demo):
    seed = demo.corpus.documents[0]
    docs = []
    for name, count in (("products", 50), ("payments", 1), ("invoices", 1)):
        for index in range(count):
            key = f"{name}-{index}"
            source = seed.source.model_copy(
                update={"service": name, "id": f"src-{key}", "path": key}
            )
            docs.append(
                seed.model_copy(
                    update={
                        "id": key,
                        "source": source,
                        "kind": "flow",
                        "title": "Checkout",
                        "content": "📱" * 850,
                        "payload": {},
                        "operation_id": None,
                    }
                )
            )
    corpus = demo.corpus.model_copy(update={"documents": docs})
    calls = []

    class Retriever:
        mode = "azure_hybrid"

        def search(self, body, limit):
            return [d for d in docs if d.source.service == body.service][:limit]

    def parse(**kwargs):
        assert "cross-service-analysis (v1)" in kwargs["instructions"]
        assert "handoff" in kwargs["instructions"]
        calls.append(kwargs["input"])
        first = json.loads(kwargs["input"])["evidence"][0]
        section = PlanSection(
            type="explanation",
            title="Checkout",
            text="Checkout",
            source_ids=[first["sourceId"]],
            document_id=None,
            rule_ids=[],
            generated_example_json=None,
        )
        return response(AnswerPlan(status="answered", sections=[section], limitations=[]))

    model = planner(parse)
    options = []

    def scoped_client(**kwargs):
        options.append(kwargs)
        return model.client

    model.client.with_options = scoped_client
    service = KnowledgeService(corpus, Retriever(), model, max_candidates=50)
    answer = service.query(
        Query(
            question="Compare checkout in Orders, Products and Payments",
            service="all",
            snapshot_id=corpus.snapshot_id,
        )
    )
    assert len(calls) == 3
    assert len(options) == 3
    assert all(o["max_retries"] == 0 and 0 < o["timeout"] <= 45 for o in options)
    assert 58_000 < sum(len(call.encode()) for call in calls) <= MAX_INPUT_BYTES
    products = [
        e for call in calls for e in json.loads(call)["evidence"] if e["service"] == "products"
    ]
    assert answer.status == "partial"
    assert {s.id for s in answer.sources} == {"src-products-0", "src-payments-0", "src-invoices-0"}
    assert [item for item in answer.limitations if "shared evidence" in item] == [
        f"Products: the shared evidence budget excluded {50 - len(products)} retrieved documents."
    ]


def test_status_is_not_downgraded_for_an_uncited_truncated_document(demo):
    doc = next(d for d in demo.corpus.documents if d.kind == "scenario").model_copy(deep=True)
    doc.content = "A documented scenario"
    other = doc.model_copy(deep=True)
    other.id = other.source.id = "long"
    other.content = "x" * 5000
    context = build_context("Which scenario?", [doc, other])
    assert context.limited and not context.dropped_documents
    plan = AnswerPlan(
        status="answered",
        limitations=[],
        sections=[
            PlanSection(
                type="scenario",
                title="Scenario",
                text="",
                document_id=doc.id,
                source_ids=[],
                rule_ids=[],
                generated_example_json=None,
            )
        ],
    )
    checked = context.check(plan)
    assert checked.status == "answered" and checked.limitations
    plan.status = "partial"
    assert context.check(plan).status == "partial"
    plan.status = "answered"
    plan.sections[0].document_id = other.id
    assert context.check(plan).status == "partial"


def test_compact_response_metadata_preserves_original_refs_and_bounds(demo):
    doc = next(d for d in demo.corpus.documents if d.kind == "api_contract").model_copy(deep=True)
    doc.payload["operation"] = {
        "responses": {
            "200": {
                "description": "OK",
                "content": {
                    "application/json": {
                        "schema": {"type": "object", "properties": {"private": {}}}
                    }
                },
            },
            "404": {"description": "Missing"},
            "x-hidden": {},
        }
    }
    doc.payload["sourceOperation"] = {
        "responses": {
            "200": {
                "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Phone"}}}
            }
        }
    }
    row = build_context("Show response", [doc]).body["evidence"][0]
    assert row["responseSummary"] == {
        "200": {
            "description": "OK",
            "schemas": {"application/json": {"$ref": "#/components/schemas/Phone"}},
        },
        "404": {"description": "Missing"},
    }
    doc.payload["operation"]["responses"]["404"]["description"] = "📱" * 1000
    row = build_context("Show response", [doc]).body["evidence"][0]
    assert (
        row["contentLimited"] and len(row["responseSummary"]["404"]["description"].encode()) <= 320
    )


def test_incremental_context_budget_matches_full_utf8_serialization(demo, monkeypatch):
    from knowledge_assistant.infrastructure.planning import evidence_context as context

    seed = next(d for d in demo.corpus.documents if d.kind == "flow")
    docs = []
    for i in range(3):
        doc = seed.model_copy(deep=True)
        doc.id = doc.source.id = f"źródło-{i}"
        doc.content = '📱 "cena"\n' * (80 if i == 1 else 1)
        docs.append(doc)
    q = "Porównaj telefony"
    exact = len(encoded(build_context(q, docs[:2]).body))
    monkeypatch.setattr(context, "MAX_INPUT_BYTES", exact)
    at = build_context(q, docs)
    assert list(at.document_sources) == [docs[0].id, docs[1].id]
    assert len(encoded(at.body)) == exact and at.dropped_documents
    monkeypatch.setattr(context, "MAX_INPUT_BYTES", exact - 1)
    below = build_context(q, docs)
    assert list(below.document_sources) == [docs[0].id, docs[2].id]
    assert len(encoded(below.body)) < exact and below.dropped_documents
