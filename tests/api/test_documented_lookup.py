import pytest
from fastapi.testclient import TestClient

from knowledge_assistant.api.app import create_app
from knowledge_assistant.application.services.documented_lookup import (
    component_fields,
    component_plan,
    order_lookup,
)
from knowledge_assistant.domain.errors import ModelSelectionError


class InvalidPlanner:
    mode = "model"
    calls = 0

    def plan(self, question, documents):
        self.calls += 1
        raise ModelSelectionError("unverified selection")


def ask(corpus, service, question):
    planner = InvalidPlanner()
    with TestClient(create_app(corpus=corpus, planner=planner)) as client:
        response = client.post(
            "/api/v1/query",
            json={"question": question, "service": service, "snapshotId": corpus.snapshot_id},
        )
    return response, planner.calls


@pytest.fixture
def policy(demo):
    doc = next(d for d in demo.corpus.documents if d.kind == "validation")
    doc.payload.update(
        policyRole="published_only",
        normalizedRules=[
            {"field": "ElectronicDetails", "description": f"{field} cannot be blank."}
            for field in ("CPU", "GPU", "Display")
        ],
    )
    return doc


@pytest.mark.parametrize(
    ("question", "fields"),
    [
        ("Can I skip the CPU or GPU on a new phone?", ["CPU", "GPU"]),
        ("Czy przy zapisie telefonu można pominąć CPU lub GPU?", ["CPU", "GPU"]),
        ("Can I leave the graphics processor empty?", ["GPU"]),
        ("Is CPU required?", ["CPU"]),
    ],
)
def test_component_rules_only(demo, policy, question, fields):
    response, calls = ask(demo.corpus, "products", question)
    assert response.status_code == 200 and calls == 0
    data = response.json()
    assert data["answerMode"] == "evidence" and data["status"] == "partial"
    assert data["limitations"]
    (section,) = data["sections"]
    assert section["sourceIds"] == [policy.source.id]
    assert [r["description"] for r in section["rules"]] == [f"{f} cannot be blank." for f in fields]


@pytest.mark.parametrize(
    "question", ["Jak znaleźć fakturę po ID zamówienia?", "Find invoice by order ID"]
)
def test_order_contract(demo, question):
    doc = next(d for d in demo.corpus.documents if d.kind == "api_contract")
    doc.source.service = "invoices"
    doc.operation_id = "lookupOrderInvoice"
    doc.payload.update(
        method="GET",
        path="/invoices/by-order/{orderId}",
        operationId=doc.operation_id,
        operation={
            "parameters": [{"in": "path", "name": "orderId"}],
            "responses": {"200": {"description": "found"}},
        },
    )
    response, calls = ask(demo.corpus, "invoices", question)
    assert response.status_code == 200 and calls == 0
    data = response.json()
    assert data["status"] == "answered" and data["answerMode"] == "evidence"
    (section,) = data["sections"]
    assert section["path"] == doc.payload["path"]
    assert section["sourceIds"] == [doc.source.id]


@pytest.mark.parametrize(
    "question",
    [
        "Is CPU required and what tests prove it?",
        "Can I skip CPU or RAM?",
        "Can I skip CPU? Is GPU required?",
    ],
)
def test_other_requests_keep_normal_planning(question):
    assert not component_fields(question)


@pytest.mark.parametrize(
    "question",
    [
        "What if invoice by order ID is pending?",
        "Find order by invoice ID",
        "Find invoice by order ID or invoice ID",
    ],
)
def test_other_invoice_intents(question):
    assert not order_lookup(question)


def test_policy_must_be_unique_and_in_scope(policy):
    question = "Can I skip CPU?"
    fields = component_fields(question)
    snapshot = policy.source.snapshot_id
    other = policy.model_copy(deep=True)
    other.id += "-other"
    assert component_plan(question, fields, [policy, other], snapshot) is None
    assert component_plan(question, fields, [policy], "stale") is None
    other.source.service = "users"
    assert component_plan(question, fields, [other], snapshot) is None


def test_incomplete_rules_do_not_hide_invalid_model_output(demo, policy):
    policy.payload["normalizedRules"] = policy.payload["normalizedRules"][:1]
    response, calls = ask(demo.corpus, "products", "Can I skip the CPU or GPU on a new phone?")
    assert calls == 1
    assert response.status_code == 503
    assert response.json()["code"] == "answer_verification_failed"
