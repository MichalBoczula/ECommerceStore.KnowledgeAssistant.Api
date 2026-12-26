import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.evaluation.faq import (
    FaqEvaluation,
    citation_runs,
    evaluate_faq,
    faq_sources,
)
from knowledge_assistant.application.services.context_expansion import expand_context
from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.faq_relevance import preferred_match
from knowledge_assistant.infrastructure.ingestion.faq import FaqCatalog, attach_faq

QUESTION = "How does saving a handset affect stock?"
FLOW = {"kind": "flow", "reference": "Create mobile phone"}
POLICY = {"kind": "validation", "reference": "Mobile phone validation"}


def catalog(*alts, second=None):
    entry = dict(
        id="PROD-FAQ-01",
        service="products",
        question=QUESTION,
        target=dict(kind="api_contract", reference="createMobilePhone"),
        alternatives=list(alts),
    )
    entries = [entry]
    if second:
        entries.append(dict(entry, id="PROD-FAQ-02", question=second, alternatives=[POLICY]))
    return FaqCatalog.model_validate(dict(schemaVersion=1, language="en", entries=entries))


def test_links_are_per_question_and_bounded(demo):
    corpus = demo.corpus
    second = "Which camera specifications are mandatory for handset creation?"
    attach_faq(corpus, catalog(FLOW, second=second))
    sources = faq_sources(corpus)
    primary, flow = sources["PROD-FAQ-01"]
    _, policy = sources["PROD-FAQ-02"]
    assert "faqAliases" not in flow.payload

    def expand(q, hits, limit=2):
        query = Query(question=q, service="products", snapshot_id=corpus.snapshot_id)
        return expand_context(hits, corpus, query, limit)

    assert expand(QUESTION.upper(), []) == [primary, flow]
    assert expand(second, [flow]) == [primary, policy]
    assert expand(QUESTION, [flow], 1) == [primary]
    assert expand("How does saving a handset affect stock today?", [policy, primary]) == [
        primary,
        flow,
    ]
    assert expand(QUESTION, [flow, primary], 12).count(flow) == 1
    attach_faq(corpus, catalog())
    assert faq_sources(corpus) == {"PROD-FAQ-01": (primary,)}
    assert "faqAlternativeIds" not in primary.payload


def test_tied_aliases_do_not_borrow_links(demo):
    corpus = demo.corpus
    attach_faq(corpus, catalog(FLOW, second="How does saving a handset affect stock tomorrow?"))
    primary, flow = faq_sources(corpus)["PROD-FAQ-01"]
    assert preferred_match(
        "How does saving a handset affect stock today?", corpus.documents, [flow, primary]
    ) == (primary, None)


def test_invalid_links_fail_before_mutation(demo):
    corpus = demo.corpus
    attach_faq(corpus, catalog(FLOW))
    _, flow = faq_sources(corpus)["PROD-FAQ-01"]
    flow.payload["value"] = {"actionName": "another-name"}
    before = corpus.model_dump()
    with pytest.raises(ValueError, match="duplicate targets"):
        catalog(FLOW, FLOW)
    with pytest.raises(ValueError, match="same document"):
        attach_faq(corpus, catalog(FLOW, dict(FLOW, reference="another-name")))
    with pytest.raises(ValueError, match="exactly one"):
        attach_faq(corpus, catalog(dict(FLOW, reference="missing")))
    assert corpus.model_dump() == before


@pytest.mark.parametrize("change", [dict(service="users"), dict(snapshot_id="other")])
def test_alternative_scope_is_verified(demo, change):
    corpus = demo.corpus
    attach_faq(corpus, catalog(FLOW))
    _, flow = faq_sources(corpus)["PROD-FAQ-01"]
    flow.source = flow.source.model_copy(update=change)
    with pytest.raises(EvidenceVerificationError):
        faq_sources(corpus)


@pytest.mark.parametrize(
    ("order", "strict", "approved"),
    [("a", None, 1), ("aap", 3, 1), ("pa", 1, 1), ("x", None, None)],
)
def test_scores_use_first_verified_hit_per_question(demo, order, strict, approved):
    corpus = demo.corpus
    attach_faq(corpus, catalog(FLOW))
    primary, flow = faq_sources(corpus)["PROD-FAQ-01"]
    docs = dict(p=primary, a=flow, x=flow.model_copy(update={"source": primary.source}))
    suite = FaqEvaluation.model_validate(
        dict(
            schemaVersion=1,
            language="en",
            cases=[dict(faqId="PROD-FAQ-01", question="Does stock change?")],
        )
    )
    retriever = SimpleNamespace(mode="local", search=lambda q, limit: [docs[k] for k in order])
    result = evaluate_faq(corpus, retriever, suite)
    (row,) = result["cases"]
    assert (row["rank"], row["approvedRank"]) == (strict, approved)
    assert result["retrieved"] == int(strict is not None)
    assert result["anyApproved"]["retrieved"] == int(approved is not None)
    assert result["byService"]["products"]["anyApproved"] == result["anyApproved"]


def test_price_and_recovery_mappings():
    entries = {
        e.id: e
        for e in FaqCatalog.model_validate_json(Path("knowledge/faq-en.json").read_bytes()).entries
    }
    assert entries["PROD-FAQ-05"].target.reference == "CreateMobilePhone"
    assert {t.reference for t in entries["PAY-FAQ-20"].alternatives} == {
        "PAY23-04",
        "PAY09-07",
        "PAY09-09",
        "PAY09-35",
    }


@pytest.mark.parametrize(
    ("order", "complete"), [("p", False), ("ss", False), ("ps", True), ("sa", True)]
)
def test_complementary_sources_are_required_but_not_substitutes(demo, order, complete):
    corpus = demo.corpus
    data = catalog(POLICY).model_dump()
    data["entries"][0]["supporting"] = [FLOW]
    attach_faq(corpus, FaqCatalog.model_validate(data))
    primary, alt = faq_sources(corpus)["PROD-FAQ-01"]
    flow = next(d for d in corpus.documents if d.kind == "flow")
    docs = dict(p=primary, s=flow, a=alt)
    retriever = SimpleNamespace(mode="local", search=lambda q, limit: [docs[k] for k in order])
    suite = FaqEvaluation.model_validate(
        dict(
            schemaVersion=1,
            language="en",
            cases=[dict(faqId="PROD-FAQ-01", question="Does stock change?")],
        )
    )
    result = evaluate_faq(corpus, retriever, suite)
    assert result["bundles"] == {"total": 1, "complete": int(complete)}
    assert result["anyApproved"]["retrieved"] == int(order != "ss")
    assert result["cases"][0]["missingSupportingPaths"] == (
        [] if "s" in order else [flow.source.path]
    )
    attach_faq(corpus, catalog())
    assert "faqSupportingIds" not in primary.payload


def linked_case(demo):
    scenario = next(d for d in demo.corpus.documents if d.kind == "scenario")
    run = next(d for d in demo.corpus.documents if d.kind == "execution")
    scenario.operation_id = run.operation_id = "createMobilePhone"
    run.source = scenario.source.model_copy(
        update={"id": "run-source", "path": "allure-results/result.json"}
    )
    scenario.payload = {"executionDocumentIds": [run.id]}
    run.payload = {"scenarioDocumentIds": [scenario.id], "status": "passed"}
    return scenario, run


def test_only_approved_scenario_can_delegate_to_its_run(demo):
    scenario, run = linked_case(demo)
    primary = next(d for d in demo.corpus.documents if d.kind == "api_contract")
    primary.payload["faqSupportingIds"] = {"a": [scenario.id]}
    primary.payload["faqAllureExamples"] = {
        "a": [{"executionDocumentId": run.id, "coverage": "related"}]
    }
    by_id = {d.id: d for d in demo.corpus.documents}
    assert citation_runs((primary,), by_id) == {}
    assert citation_runs((primary, scenario), by_id) == {run.source.id: scenario.source.id}


@pytest.mark.parametrize(
    "change",
    [
        "failed",
        "skipped",
        "one_way",
        "ambiguous",
        "missing",
        "scenario",
        "snapshot_id",
        "service",
        "commit_sha",
        "bundle_sha256",
        "operation",
        "operations",
        "unknown",
    ],
)
def test_failed_or_unverified_run_is_not_equivalent(demo, change):
    case, run = linked_case(demo)
    if change in {"failed", "skipped"}:
        run.payload["status"] = change
    elif change == "one_way":
        run.payload.pop("scenarioDocumentIds")
    elif change == "ambiguous":
        run.payload["scenarioDocumentIds"].append("other")
    elif change == "missing":
        case.payload.pop("executionDocumentIds")
    elif change == "scenario":
        run.kind = "scenario"
    elif change == "operation":
        run.operation_id = "different"
    elif change == "operations":
        run.payload["operationIds"] = [case.operation_id, "other"]
    elif change == "unknown":
        case.operation_id = run.operation_id = None
    else:
        setattr(run.source, change, "other")
    assert not citation_runs((case,), {run.id: run})


@pytest.mark.parametrize("capture", ["legacy", "approved"])
def test_replay_checks_original_before_rescoring_only_cited_evidence(demo, tmp_path, capture):
    corpus = demo.corpus
    scenario, run = linked_case(demo)
    scenario.payload["scenarioIds"] = ["verified"]
    attach_faq(corpus, catalog(FLOW))
    _, flow = faq_sources(corpus)["PROD-FAQ-01"]
    identity = "PROD-FAQ-01-english"
    path = tmp_path / f"{identity}.json"
    args = SimpleNamespace(
        corpus=tmp_path / "corpus.json",
        catalog=tmp_path / "faq.json",
        suite=tmp_path / "suite.json",
        cases=tmp_path / "cases.json",
        answers=tmp_path,
        max_cases=1,
        case_id=[],
    )
    args.corpus.write_text(corpus.model_dump_json(by_alias=True))
    args.catalog.write_text(
        catalog({"kind": "scenario", "reference": "verified"}).model_dump_json(by_alias=True)
    )
    args.suite.write_text(
        json.dumps(
            [{"id": "PROD-FAQ-01", "services": ["products"], "questions": {"english": QUESTION}}]
        )
    )
    args.cases.write_text(
        json.dumps([dict(id=identity, q=QUESTION, group="products", expected="other")])
    )
    section = dict(type="explanation", title="Title", content="Example", sourceIds=[flow.source.id])
    answer = dict(
        requestId="request",
        snapshotId=corpus.snapshot_id,
        service="products",
        status="answered",
        answerMode="model",
        retrievalMode="local_keyword",
        isDemo=corpus.is_demo,
        sections=[section],
        sources=[d.source.model_dump(mode="json", by_alias=True) for d in (flow, run, scenario)],
        limitations=[],
    )
    record = dict(id=identity, answer=answer, status="answered", hit=capture == "approved")
    if capture == "approved":
        record["legacy"] = False
    replay = runpy.run_path("scripts/replay-faq-citations.py")["replay"]
    path.write_text(json.dumps(record))
    initial = replay(args)
    assert initial["originalHit"] == int(capture == "approved")
    assert initial["anyEquivalent"] == 0
    section["sourceIds"].append(run.source.id)
    path.write_text(json.dumps(record))
    updated = replay(args)
    assert updated["anyApproved"] == 0 and updated["anyEquivalent"] == 1
    assert updated["cases"][0]["citedRuns"] == {run.source.id: scenario.source.id}
    record["hit"] = not record["hit"]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Original score mismatch"):
        replay(args)
