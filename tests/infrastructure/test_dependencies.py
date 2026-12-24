import hashlib
import json
import runpy
from pathlib import Path

import pytest

from knowledge_assistant.domain.models import Corpus, Document, Source
from knowledge_assistant.infrastructure.ingestion.dependencies import attach_dependencies
from knowledge_assistant.infrastructure.ingestion.json_source import read
from knowledge_assistant.infrastructure.ingestion.publication import publish_import
from knowledge_assistant.infrastructure.retrieval.indexing_io import verified_corpus

CATALOG = read(Path("knowledge/dependencies.json"))
EXTRACT = runpy.run_path("scripts/extract-dependencies.py")


def snapshot():
    documents = []
    for row in CATALOG:
        for role in ["caller", "provider"]:
            name = row[role]
            identity = name + "-" + row["operationId"]
            if role == "caller" and any(d.source.service == name for d in documents):
                continue
            provider = role == "provider"
            source = Source(
                id="s-" + identity,
                title=identity,
                path="test",
                service=name,
                snapshot_id="test-v1",
                commit_sha=row[role + "Revision"],
                bundle_sha256="a" * 64,
            )
            documents.append(
                Document(
                    id=identity,
                    source=source,
                    kind="api_contract" if provider else "flow",
                    title=identity,
                    content="test",
                    operation_id=row["operationId"] if provider else None,
                    payload={
                        "provenance": {"repository": row[role + "Repository"]},
                        "method": row["method"],
                        "path": row["path"],
                    },
                )
            )
    return Corpus(
        snapshot_id="test-v1", version="v1", manifest_sha256="b" * 64, documents=documents
    )


def test_pinned_edges_survive_publication_without_reversing_payments(tmp_path):
    corpus = snapshot()
    warnings = attach_dependencies(corpus, CATALOG)
    assert len(warnings) == 1 and "excluded Pact" in warnings[0]
    output, audit = tmp_path / "corpus.json", tmp_path / "report.json"
    publish_import(corpus, [], output, audit, dependency_warnings=warnings)
    assert read(audit)["dependencyWarnings"] == warnings
    restored = verified_corpus(output, audit)
    assert restored == corpus
    assert len(restored.dependencies) == 5
    products, *orders = restored.dependencies
    assert (products.caller, products.provider, products.operation_id) == (
        "invoices",
        "products",
        "GetMobilePhonesByIds",
    )
    assert products.pact is None
    assert all((e.caller, e.provider) == ("payments", "invoices") for e in orders)
    assert sum(len(e.pact.interactions) for e in orders) == 10
    assert len(orders[0].calls) == 2
    for edge in restored.dependencies:
        assert edge.snapshot_id == restored.snapshot_id
        assert any(
            d.id == edge.provider_document_id and d.source.id == edge.provider_source_id
            for d in restored.documents
        )


def test_openapi_alone_and_old_corpus_have_no_edges():
    corpus = snapshot()
    assert attach_dependencies(corpus, []) == []
    assert "dependencies" not in corpus.model_dump()
    with pytest.raises(ValueError):
        attach_dependencies(corpus, [{**CATALOG[0], "calls": []}])


@pytest.mark.parametrize(
    "case", ["missing", "duplicate", "changed", "stale", "wrong_repo", "no_caller"]
)
def test_unresolved_links_are_not_emitted(case):
    corpus = snapshot()
    doc = next(d for d in corpus.documents if d.source.service == "products")
    if case == "missing":
        corpus.documents.remove(doc)
    elif case == "duplicate":
        corpus.documents.append(doc.model_copy(update={"id": "dup"}))
    elif case == "changed":
        doc.operation_id = "Other"
    elif case == "stale":
        doc.source.commit_sha = "a" * 40
    elif case == "wrong_repo":
        doc.payload["provenance"]["repository"] = "Other/Products"
    else:
        corpus.documents = [doc]
    assert attach_dependencies(corpus, CATALOG[:1])
    assert not corpus.dependencies


def test_reject_conflicting_bindings_and_mixed_snapshots():
    corpus = snapshot()
    with pytest.raises(ValueError, match="Duplicate"):
        attach_dependencies(corpus, CATALOG[:1] * 2)
    corpus.documents[-1].source.snapshot_id = "other"
    with pytest.raises(ValueError, match="Mixed"):
        attach_dependencies(corpus, CATALOG)


def test_extraction_needs_a_unique_reviewed_call_site():
    call_site = EXTRACT["call_site"]
    assert call_site("client", b"# call()\nawait call()", "call()").line == 2
    for raw in [b"// call()", b"call()\ncall()"]:
        with pytest.raises(ValueError, match="ambiguous"):
            call_site("client", raw, "call()")


def test_pact_direction_digest_pending_and_route_match():
    request = {"method": "GET", "path": "/orders/10000000-0000-4000-8000-000000000001"}
    pact = {
        "consumer": {"name": "payments"},
        "provider": {"name": "invoice"},
        "interactions": [
            {"request": request},
            {"request": request, "pending": True},
            {"request": {**request, "path": "/orders/summary"}},
        ],
    }
    raw = json.dumps(pact).encode()
    metadata = {
        "contractSha256": hashlib.sha256(raw).hexdigest(),
        "repository": "org/billing",
        "commitSha": "a" * 40,
        "interactionCount": 3,
    }

    def lookup(method):
        return EXTRACT["pact_for"](
            lambda _, path: json.dumps(metadata).encode() if path.endswith("source.json") else raw,
            "payments",
            "invoices",
            method,
            "/orders/{orderId}",
            "org/billing",
        )

    assert lookup("GET").interactions == [0]
    assert lookup("POST") is None
    metadata["contractSha256"] = "0" * 64
    with pytest.raises(ValueError, match="digest"):
        lookup("GET")
    pact["consumer"]["name"] = "invoice"
    raw = json.dumps(pact).encode()
    metadata["contractSha256"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="identity"):
        lookup("GET")


def test_real_catalog_preserves_parallel_operations_and_excludes_stale_pact():
    from knowledge_assistant.application.contracts import Query
    from knowledge_assistant.application.services.dependency_answers import answer_dependencies
    from knowledge_assistant.domain.dependency_graph import DependencyGraph

    corpus = snapshot()
    attach_dependencies(corpus, CATALOG)
    q = Query(
        service="all",
        snapshot_id=corpus.snapshot_id,
        question="How does Payments depend on Products?",
    )
    answer = answer_dependencies(q, DependencyGraph(corpus), False)
    assert len(answer.dependency_edges) == 5
    assert len(answer.sources) == 12
    assert sum("#L" in source.path for source in answer.sources) == 6
    assert [s.path for s in answer.sources if s.path.startswith("contracts/pact/")] == [
        "contracts/pact/payments-invoice.json"
    ]


def test_checkout_with_pinned_catalog_keeps_actual_directions_and_pact_citations():
    from knowledge_assistant.application.contracts import Query
    from knowledge_assistant.application.services.evidence_planner import EvidencePlanner
    from knowledge_assistant.application.services.knowledge_service import KnowledgeService
    from knowledge_assistant.infrastructure.retrieval.local_retriever import LocalRetriever

    corpus = snapshot()
    attach_dependencies(corpus, CATALOG)
    # Use one cited flow per actor, explicitly linked to its own provider operations.
    for service in ("invoices", "payments", "products"):
        docs = [d for d in corpus.documents if d.source.service == service]
        flow = docs[0].model_copy(deep=True)
        flow.source.id = flow.id = "flow-" + service
        flow.operation_id = None
        flow.kind = "flow"
        flow.title = "Checkout"
        flow.content = "Checkout " + service
        flow.payload["operationIds"] = [d.operation_id for d in docs if d.operation_id]
        corpus.documents.append(flow)
    service = KnowledgeService(corpus, LocalRetriever(corpus), EvidencePlanner())
    answer = service.query(
        Query(service="all", snapshot_id="test-v1", question="Jak działa checkout?")
    )
    assert answer.status == "partial"
    summary = answer.sections[0]
    assert "Payments wywołuje Orders / Invoices, aby zmienić status zamówienia" in summary.content
    assert "Orders / Invoices wywołuje Products, aby pobrać telefony" in summary.content
    assert "Orders / Invoices wywołuje Payments" not in summary.content
    assert len(answer.dependency_edges) == 5
    assert all(set(edge.source_ids) <= set(summary.source_ids) for edge in answer.dependency_edges)
    assert any(s.title.startswith("Pact") and s.id in summary.source_ids for s in answer.sources)


def test_judge_requires_verified_caller_direction():
    from knowledge_assistant.application.contracts import Query
    from knowledge_assistant.application.evaluation.judge import evidence_packet
    from knowledge_assistant.application.services.dependency_answers import answer_dependencies
    from knowledge_assistant.domain.dependency_graph import DependencyGraph
    from knowledge_assistant.domain.errors import EvidenceVerificationError

    corpus = snapshot()
    attach_dependencies(corpus, CATALOG)
    graph = DependencyGraph(corpus)
    query = Query(
        question="Does invoices call products?", service="all", snapshot_id=corpus.snapshot_id
    )
    answer = answer_dependencies(query, graph, False)
    packet = evidence_packet(query, answer, corpus, graph)
    assert packet["verifiedBindings"][0]["caller"] == "invoices"
    assert packet["verifiedBindings"][0]["provider"] == "products"
    answer.dependency_edges[0].caller = "products"
    with pytest.raises(EvidenceVerificationError):
        evidence_packet(query, answer, corpus, graph)
