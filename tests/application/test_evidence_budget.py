import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.services.evidence_budget import select_evidence
from knowledge_assistant.application.services.evidence_projection import MAX_DOCUMENT_BYTES
from knowledge_assistant.application.services.query_planning import SearchTask
from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.models import Document, Source


def hit(name, index, kind="flow", operation="checkout", content="Checkout"):
    identity = f"{name}-{index}"
    return Document(
        id=identity,
        kind=kind,
        title="Checkout",
        content=content,
        source=Source(
            id="src-" + identity,
            service=name,
            snapshot_id="v1",
            path=identity,
            commit_sha="a" * 40,
            bundle_sha256="b" * 64,
            title="Document",
        ),
        payload={"operationIds": [operation]},
    )


def select(results, limit, required=None, **options):
    query = Query(service="all", snapshot_id="v1", question="Co z płatnością? 📱")
    tasks = {name: SearchTask(query, name) for name in results}
    return select_evidence(
        tasks, results, set(results) if required is None else required, limit, **options
    )


def test_one_slot_per_step_then_unused_capacity_goes_to_products():
    products = [hit("products", i) for i in range(50)]
    payment = hit("payments", 0)
    order = hit("invoices", 0)
    hits = {"products": products, "payments": [payment], "invoices": [order]}
    result = select(hits, 5)
    assert result.documents == {
        "products": products[:3],
        "payments": [payment],
        "invoices": [order],
    }
    assert result.omitted == {"products": 47}
    assert select(hits, 5) == result


def test_required_before_optional_and_scarcity_when_slots_run_out():
    hits = {
        "users": [hit("users", 0)],
        "products": [hit("products", i) for i in range(5)],
        "payments": [hit("payments", 0, content="Payment timeout" * 100)],
    }
    result = select(hits, 1, required={"products", "payments"})
    assert result.documents["payments"] == hits["payments"]
    assert result.omitted == {"products": 5, "users": 1}


def test_diverse_types_and_operations_preserve_rank_and_citations():
    a, b = hit("products", 1), hit("products", 2)
    c = hit("products", 3, operation="other")
    d = hit("products", 4, kind="scenario")
    e = hit("products", 5, kind="execution")
    result = select({"products": [a, b, a.model_copy(deep=True), c, d, e]}, 4)
    assert result.documents["products"] == [a, d, e, c]
    assert result.omitted == {"products": 1}
    assert result.documents["products"][0].source is a.source


def test_exact_duplicate_does_not_consume_a_slot_or_count_as_lost_evidence():
    doc = hit("products", 1)
    result = select({"products": [doc, doc.model_copy(deep=True)]}, 1)
    assert result.documents == {"products": [doc]}
    assert not result.omitted


def test_exact_byte_boundary_reserves_space_for_a_later_service():
    short = hit("products", 0)
    long = hit("products", 1, content="🍎" * 700)
    payment = hit("payments", 2, content="€" * 200)
    minimal = {"products": [short], "payments": [payment]}
    needed = select(minimal, 2).input_bytes
    hits = {"products": [long, short], "payments": [payment]}
    result = select(hits, 3, byte_limit=needed)
    assert result.documents == minimal
    assert result.input_bytes == needed
    assert result.omitted == {"products": 1}
    smaller = select(hits, 3, byte_limit=needed - 1)
    assert smaller.input_bytes < needed
    assert sum(map(len, smaller.documents.values())) == 1


def test_record_larger_than_limit_cannot_block_a_later_usable_record():
    oversized = hit("payments", 1, operation="a" * MAX_DOCUMENT_BYTES)
    usable = hit("payments", 2)
    result = select({"payments": [oversized, usable]}, 1)
    assert result.documents["payments"] == [usable]
    assert result.omitted == {"payments": 1}


@pytest.mark.parametrize("conflict", ["snapshot", "source", "document", "service"])
def test_verify_even_evidence_that_would_be_omitted(conflict):
    doc = hit("products", 0)
    bad = doc.model_copy(deep=True)
    if conflict == "snapshot":
        bad.source.snapshot_id = "v2"
    elif conflict == "source":
        bad.id = "different"
        bad.source.commit_sha = "d" * 40
    elif conflict == "service":
        bad.source.service = "payments"
    else:
        bad.content = "changed"
    with pytest.raises(EvidenceVerificationError):
        select({"products": [doc, bad]}, 1)
