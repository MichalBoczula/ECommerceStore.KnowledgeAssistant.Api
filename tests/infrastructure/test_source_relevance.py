import json
from pathlib import Path

import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.services.context_expansion import expand_context
from knowledge_assistant.application.services.evidence_budget import select_evidence
from knowledge_assistant.application.services.evidence_projection import encoded
from knowledge_assistant.application.services.query_planning import SearchTask
from knowledge_assistant.domain.faq_relevance import preferred_source
from knowledge_assistant.domain.semantic.normalization import normalize_question
from knowledge_assistant.infrastructure.planning.evidence_context import build_context

QUESTION = "Can I register a new handset for the winter sale?"
ALIAS = "How do I register a new phone for the winter sale?"


def query(text):
    return Query(question=text, service="products", snapshot_id="demo-v1")


def target(demo, kind):
    return next(d for d in demo.corpus.documents if d.kind == kind)


def test_paraphrase_promotes_existing_hit_without_promoting_an_execution(demo):
    contract = target(demo, "api_contract")
    contract.payload["faqAliases"] = {"test": ALIAS}
    unrelated = target(demo, "flow")
    contract.payload["faqAllureExamples"] = {
        "test": [{"executionDocumentId": target(demo, "execution").id}]
    }
    docs = expand_context([unrelated, contract], demo.corpus, query(QUESTION), 2)
    assert docs[0] == contract
    assert target(demo, "execution") not in docs
    assert "faqMatch" not in build_context(QUESTION, docs).body["evidence"][0]
    assert expand_context([], demo.corpus, query(QUESTION), 2) == []


@pytest.mark.parametrize(
    "text",
    [
        QUESTION.replace("register", "delete"),
        QUESTION.replace("winter", "winter 2027"),
        QUESTION.replace("register", "not register"),
        QUESTION + " GET /items",
        "phone",
    ],
)
def test_conflicting_or_weak_hint_does_not_change_rank(demo, text):
    contract = target(demo, "api_contract")
    contract.payload["faqAliases"] = {"test": ALIAS}
    hits = [target(demo, "scenario"), contract]
    assert preferred_source(text, demo.corpus.documents, hits) == []


def test_competing_target_even_outside_hits_prevents_promotion(demo):
    contract = target(demo, "api_contract")
    contract.payload["faqAliases"] = {"test": ALIAS}
    other = target(demo, "validation")
    other.payload["faqAliases"] = {"other": ALIAS.replace("How do I", "Can I")}
    hits = [target(demo, "scenario"), contract]
    assert preferred_source(QUESTION, demo.corpus.documents, hits) == []


def test_exact_source_first_and_accounted_for_in_shared_budget(demo):
    contract = target(demo, "api_contract")
    contract.payload["faqAliases"] = {"test": ALIAS}
    docs = [target(demo, "flow"), contract]
    context = build_context(ALIAS, docs)
    first = context.body["evidence"][0]
    assert first["documentId"] == contract.id and first["faqMatch"] == "exact"
    assert "faqAliases" not in first
    task = SearchTask(query(ALIAS), "products")
    size = len(encoded(context.body))
    selected = select_evidence({"products": task}, {"products": docs}, {"products"}, 2, size)
    assert selected.input_bytes == size and not selected.omitted
    assert select_evidence(
        {"products": task}, {"products": docs}, {"products"}, 2, size - 1
    ).omitted


def test_expansion_preserves_seed_order_before_document_id_and_prefers_requested_rules(demo):
    def linked(kind, identity, op):
        return target(demo, kind).model_copy(
            update={
                "id": identity,
                "operation_id": op,
                "payload": {**target(demo, kind).payload, "operationIds": [op]},
            }
        )

    hits = [linked("scenario", "best", "write"), linked("scenario", "second", "read")]
    best = linked("api_contract", "z", "write")
    second = linked("api_contract", "a", "read")
    rule = linked("validation", "rule", "write")
    foreign = best.model_copy(
        update={"id": "0", "source": best.source.model_copy(update={"snapshot_id": "stale"})}
    )
    corpus = demo.corpus.model_copy(update={"documents": [*hits, second, foreign, best, rule]})
    assert expand_context(hits, corpus, query("winter sale details"), 4) == [*hits, best, second]
    assert expand_context(hits, corpus, query("winter sale validation"), 4) == [*hits, rule, best]


def test_reviewed_targets_against_single_service_paraphrases(demo):
    """Calibration only. Simulate all targets available, with no Azure ranking or generation."""
    targets = {}
    groups = {}
    for entry in json.loads(Path("knowledge/faq-en.json").read_text(encoding="utf-8"))["entries"]:
        service = entry["service"]
        spec = entry["target"]
        key = f"{service}/{spec['kind']}/{spec['reference']}"
        targets[entry["id"]] = key
        docs = groups.setdefault(service, {})
        if key not in docs:
            docs[key] = target(demo, spec["kind"]).model_copy(
                update={"id": key, "payload": {"faqAliases": {}}}
            )
        docs[key].payload["faqAliases"][entry["id"]] = entry["question"]

    checked = selected = 0
    for case in json.loads(Path("evaluation/semantic-660.json").read_text(encoding="utf-8")):
        if case["id"] not in targets:
            continue
        docs = list(groups[case["services"][0]].values())
        for question in case["questions"].values():
            checked += 1
            if winner := preferred_source(normalize_question(question), docs, docs):
                selected += 1
                assert winner[0].id == targets[case["id"]], question
    assert checked == 480
    assert selected >= 20
    print(f"Correct FAQ targets {selected}/{checked}, abstained {checked - selected}")
