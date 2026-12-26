from unittest.mock import Mock

import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.services.evidence_planner import EvidencePlanner
from knowledge_assistant.application.services.knowledge_service import KnowledgeService
from knowledge_assistant.domain.semantic.operations import OperationMap
from knowledge_assistant.domain.semantic.topics import topic_key


def contract(seed, name, path, service="products", method="GET"):
    doc = seed.model_copy(deep=True)
    doc.id = doc.source.id = doc.operation_id = name
    doc.source.service = service
    doc.payload = {"method": method, "path": path}
    return doc


def test_ranking_retains_original_question_links_and_limit(demo):
    seed = next(d for d in demo.corpus.documents if d.kind == "api_contract")
    history = contract(seed, "GetMobilePhoneHistory", "/handsets/{id}/history")
    top = contract(seed, "GetTopMobilePhones", "/handsets/top")
    linked = next(d for d in demo.corpus.documents if d.kind == "flow").model_copy(deep=True)
    linked.payload = {"operationIds": [history.operation_id]}
    corpus = demo.corpus.model_copy(update={"documents": [history, top, linked]})
    retrieval = Mock(mode="azure_hybrid")
    retrieval.search.return_value = [top, linked]
    service = KnowledgeService(corpus, retrieval, EvidencePlanner(), max_candidates=2)
    query = Query(
        service="products", question="How are revisions sorted?", snapshot_id=corpus.snapshot_id
    )
    answer = Mock(status="answered")
    service._answer = Mock(return_value=answer)
    assert service._query(query, None) is answer
    retrieval.search.assert_called_once_with(query, 2)
    task, docs, *_ = service._answer.call_args.args
    assert task.original == query
    assert docs == [history, linked]


@pytest.mark.parametrize(
    "service,question,name,path",
    [
        ("products", "Bulk handset IDs", "GetMobilePhonesByIds", "/by-ids"),
        ("payments", "Stripe event", "receiveStripeWebhook", "/stripe"),
    ],
)
def test_supplemental_hints_require_a_unique_scoped_post(demo, service, question, name, path):
    seed = next(d for d in demo.corpus.documents if d.kind == "api_contract")
    target = contract(seed, name, path, service, "POST")
    key = topic_key(question, service)

    def index(*docs):
        return OperationMap(demo.corpus.model_copy(update={"documents": list(docs)}))

    stale = target.model_copy(deep=True)
    stale.source.snapshot_id = "old"
    other = target.model_copy(deep=True)
    other.source.service = "users"
    assert index(stale, other).hint(key, question) is None
    assert index(target, stale, other).hint(key, question) == target
    assert index(target).hint(key, name + " details") is None
    assert index(target).candidates(key, service) == ()
    duplicate = target.model_copy(deep=True)
    duplicate.id = duplicate.source.id = "second"
    assert index(target, duplicate).hint(key, question) is None


def test_price_save_ranks_both_writes_above_unrelated_quantity_policy(demo):
    from knowledge_assistant.domain.semantic.topics import price_writes, prioritize

    seed = next(d for d in demo.corpus.documents if d.kind == "api_contract")
    create = contract(seed, "CreateMobilePhone", "/phones", method="POST")
    update = contract(seed, "UpdateMobilePhone", "/phones/{id}", method="PUT")
    quantity = seed.model_copy(
        update={
            "kind": "validation",
            "operation_id": None,
            "payload": {"operationIds": ["GetMobilePhones"]},
        }
    )
    index = OperationMap(demo.corpus.model_copy(update={"documents": [create, update, quantity]}))
    relevant = price_writes("Czy mogę zapisać telefon za zero złotych?", "products", index)
    assert prioritize([quantity, update, create], relevant, True) == [update, create, quantity]
    assert not price_writes("Save my price filter", "products", index)
    assert not price_writes("Can I save the price?", "payments", index)


@pytest.mark.parametrize(
    "number,target",
    [(14, "GetMobilePhoneHistory"), (15, "GetMobilePhoneHistory"), (16, "GetTopMobilePhones")],
)
def test_revision_and_top_variants_isolate_the_selected_operation(demo, number, target):
    import json
    from pathlib import Path

    from knowledge_assistant.domain.semantic.normalization import normalize_question
    from knowledge_assistant.infrastructure.planning.evidence_context import build_context

    seed = next(d for d in demo.corpus.documents if d.kind == "api_contract")
    history = contract(seed, "GetMobilePhoneHistory", "/mobile-phones/{id}/history")
    top = contract(seed, "GetTopMobilePhones", "/mobile-phones/top")
    for doc in (history, top):
        doc.payload.update(operationId=doc.operation_id, operation={"description": doc.title})
    history.payload["operation"]["parameters"] = [
        {"name": "pageSize", "in": "query", "description": "Positive size"}
    ]
    other = next(d for d in demo.corpus.documents if d.kind == "scenario").model_copy(deep=True)
    other.operation_id = None
    other.payload = {
        "operationIds": [
            top.operation_id if target == history.operation_id else history.operation_id
        ]
    }
    corpus = demo.corpus.model_copy(update={"documents": [history, top, other]})
    retrieval = Mock(mode="azure_hybrid")
    retrieval.search.return_value = [other, top, history]
    service = KnowledgeService(corpus, retrieval, EvidencePlanner())
    service._answer = Mock(return_value=Mock(status="answered"))
    suite = json.loads(Path("evaluation/semantic-660.json").read_bytes())
    variants = next(item["questions"] for item in suite if item["id"] == f"PROD-FAQ-{number}")
    for question in variants.values():
        q = Query(
            question=normalize_question(question),
            service="products",
            snapshot_id=corpus.snapshot_id,
        )
        service._query(q, None)
        _, docs, _, mapping = service._answer.call_args.args
        assert [d.operation_id for d in docs] == [target], question
        row = build_context(q.question, docs, mapping).body["evidence"][0]
        assert row["operationDescription"] == seed.title
        if target == history.operation_id:
            assert row["parameterDescriptions"] == {"pageSize": "Positive size"}


@pytest.mark.parametrize(
    "scope,question,method,path,other",
    [
        (
            "users",
            "Clear my favorites",
            "DELETE",
            "/favorites/clients/{id}",
            "/favorites/clients/{id}/products/{productId}",
        ),
        ("invoices", "Invoice by order ID", "GET", "/invoices/by-order/{id}", "/invoices/{id}"),
        ("invoices", "Invoice metadata by ID", "GET", "/invoices/{id}", "/invoices/{id}/pdf"),
        ("invoices", "Order history", "GET", "/orders/client/{id}", "/orders/{id}"),
        ("invoices", "Get order by order ID", "GET", "/orders/{id}", "/orders-documentation/flows"),
    ],
)
def test_secondary_roles_are_unique_snapshot_hints_only(demo, scope, question, method, path, other):
    seed = next(d for d in demo.corpus.documents if d.kind == "api_contract")
    target = contract(seed, "ExpectedOperation", path, scope, method)
    distractor = contract(seed, "OtherOperation", other, scope, method)
    wrong_method = contract(seed, "PostOperation", path, scope, "POST")
    stale = contract(seed, "OldOperation", path, scope, method)
    stale.source.snapshot_id = "previous"
    key = topic_key(question, scope)
    assert key

    def index(*docs):
        return OperationMap(
            demo.corpus.model_copy(update={"documents": [distractor, wrong_method, stale, *docs]})
        )

    assert index().hint(key, question) is None
    assert index(target).hint(key, question) == target
    assert not index(target).candidates(key, scope)
    assert index(target).hint(key, "OtherOperation " + question) is None
    duplicate = contract(seed, "DuplicateOperation", path, scope, method)
    assert index(target, duplicate).hint(key, question) is None


def test_condition_supplements_only_the_resolved_operation(demo):
    seed = next(d for d in demo.corpus.documents if d.kind == "api_contract")
    contract_doc = contract(seed, "CreateCustomer", "/customers", "users", "POST")

    def case(name, operation="CreateCustomer", service="users", snapshot=None):
        d = seed.model_copy(deep=True)
        d.id = d.source.id = name
        d.source.service = service
        d.source.snapshot_id = snapshot or demo.corpus.snapshot_id
        d.kind = "scenario"
        d.operation_id = None
        d.title = d.content = "Reject a null Individual"
        d.payload = {"operationIds": [operation]}
        return d

    expected = case("linked")
    documents = [
        contract_doc,
        case("update", "UpdateIndividualData"),
        case("old", snapshot="old"),
        case("other", service="products"),
        expected,
    ]
    corpus = demo.corpus.model_copy(update={"documents": documents})
    retrieval = Mock(mode="azure_hybrid")
    retrieval.search.return_value = [contract_doc]
    service = KnowledgeService(corpus, retrieval, EvidencePlanner(), max_candidates=2)
    service._answer = Mock(return_value=Mock(status="answered"))
    q = Query(
        service="users",
        question="Customer registration with individual: null?",
        snapshot_id=corpus.snapshot_id,
    )
    service._query(q, None)
    retrieval.search.assert_called_once_with(q, 2)
    assert service._answer.call_args.args[1] == [contract_doc, expected]
