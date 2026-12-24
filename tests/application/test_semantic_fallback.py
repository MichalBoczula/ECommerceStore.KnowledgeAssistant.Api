from unittest.mock import Mock

import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.services.answer_mapping import Profile, map_answer
from knowledge_assistant.application.services.semantic_fallback import (
    Interpretation,
    resolve_semantics,
)
from knowledge_assistant.application.services.structured_query import build_query_plan
from knowledge_assistant.domain.semantic.operations import OperationMap


def interpret(corpus, text, response=None, service="all"):
    query = Query(question=text, service=service, snapshot_id=corpus.snapshot_id)
    ops = OperationMap(corpus)
    plan = build_query_plan(query, corpus, ops)
    interpreter = Mock()
    interpreter.interpret.return_value = response
    resolution = resolve_semantics(plan, map_answer(text, plan), ops, corpus.documents, interpreter)
    return resolution, interpreter.interpret


@pytest.mark.parametrize(
    "text",
    [
        "How can I add a new mobile phone?",
        "POST /mobile-phones",
        "Explain mobile phone creation and validation examples",
        "Show me the BDD scenarios for a handset",
        "Explain the checkout flow",
        "List all endpoints",
        "Explain createMobilePhone",
        "Who won the football match?",
        "Explain handset " + "x" * 800,
    ],
)
def test_no_interpreter_for_resolved_or_unanchored_questions(demo, text):
    result, call = interpret(demo.corpus, text)
    call.assert_not_called()
    assert not result.hints


@pytest.mark.parametrize(
    "labels,profile,decision",
    [
        (["O9"], Profile.OPERATION, "select"),
        (["O1", "O1"], Profile.OPERATION, "select"),
        ([], Profile.OPERATION, "select"),
        (["O1"], Profile.FAILURE, "select"),
        (["O1"], Profile.OPERATION, "abstain"),
        (["O1"], Profile.OPERATION, "clarify"),
    ],
)
def test_invalid_decisions_preserve_plan(demo, labels, profile, decision):
    reply = Interpretation(decision=decision, labels=labels, profile=profile, intent="contract")
    result, call = interpret(demo.corpus, "Where could I put a fresh handset?", reply, "products")
    call.assert_called_once()
    assert not result.hints and result.plan.route == "scoped"


def test_multiservice_list_is_balanced_and_cannot_drop_a_service(demo):
    corpus = demo.corpus
    seed = next(d for d in corpus.documents if d.kind == "api_contract")
    for i in range(12):
        doc = seed.model_copy(deep=True)
        doc.id = doc.source.id = f"doc-{i}"
        if i == 0:
            doc.source.service = "payments"
            doc.operation_id = "GetPaymentByOrderId"
            doc.payload.update(method="GET", path="/payments/{orderId}")
        corpus.documents.append(doc)
    query = "How are handsets related to payments?"
    reply = Interpretation(
        decision="select", labels=["O1"], intent="flow", profile=Profile.CROSS_SERVICE
    )
    result, call = interpret(corpus, query, reply)
    assert not result.hints
    items = call.call_args.args[0]["operations"]
    assert len(items) == 8
    assert {d["service"] for d in items[:2]} == {"products", "payments"}
    reply.labels.append("O2")
    result, call = interpret(corpus, query, reply)
    assert result.plan.required == {"products", "payments"}
    assert result.mapping.cross_service and len(result.hints) == 2
    call.assert_called_once()


def test_stale_and_foreign_documents_never_enter_the_shortlist(demo):
    corpus = demo.corpus
    seed = next(d for d in corpus.documents if d.kind == "api_contract")
    for service, snapshot in [("products", "old"), ("users", corpus.snapshot_id)]:
        other = seed.model_copy(deep=True)
        other.id = other.source.id = service
        other.source.service = service
        other.source.snapshot_id = snapshot
        other.payload["path"] = "/private"
        corpus.documents.append(other)
    result, call = interpret(corpus, "Gdzie wrzucić nowy telefon?", service="products")
    assert not result.hints
    assert [row["path"] for row in call.call_args.args[0]["operations"]] == ["/mobile-phones"]
