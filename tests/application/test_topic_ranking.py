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
